#!/usr/bin/env python3
"""
buat_dataset_unet_v2.py
Turunan buat_dataset_unet.py (v1). Cara baca ortho (resample 0,1 m), bangunan, area_split,
grid tile 1024 px, tile kosong, dan pengisian 0 di luar area SAMA dengan v1.

Yang berubah: mask jadi 3 channel supaya model bisa memisahkan bangunan berdempetan
(pola SpaceNet / TernausNetV2: body + border + contact, lalu watershed saat prediksi):
  band 1  body     piksel bangunan (sama dengan mask v1)
  band 2  border   cincin tepi di DALAM tiap bangunan, lebar --border-px (default 2 px = 20 cm)
  band 3  contact  piksel (bangunan atau celah) yang dalam radius --contact-px (default 3 px)
                   dari DUA bangunan berbeda: garis sentuh rumah dempet dan celah sempit
Border/contact dihitung dari poligon utuh sebelum dipotong area, jadi batas area split
tidak menimbulkan tepi palsu; setelah itu semua channel diisi 0 di luar area.

Output
  <out>/<split>/images/<split>_00001.tif   RGB uint8
  <out>/<split>/masks/<split>_00001.tif    3 band uint8 (0/1): body, border, contact
  <out>/preview/<split>/*.jpg              tepi body kuning, contact merah
  <out>/dataset_info.json

Contoh:
  python buat_dataset_unet_v2.py ^
    --ortho "<folder>\\jatinangor_clip.tif" ^
    --building "<folder>\\building.shp" ^
    --area "<folder>\\area_split.gpkg" ^
    --out "<folder>"
"""
import argparse
import json
import os
import random
import sys
import time

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.features import geometry_mask, rasterize
from rasterio.windows import Window, from_bounds
from scipy.ndimage import maximum_filter, minimum_filter
from shapely.ops import unary_union
from shapely.strtree import STRtree

from buat_dataset_unet import SPLITS, tile_grid
from unet_common import TARGET_GSD, open_resampled, read_rgb

BIG = np.iinfo(np.int32).max


def three_channel(ids, border_px, contact_px):
    """ids: (H,W) int32, 0 = bukan bangunan, k = bangunan ke-k. -> (3,H,W) uint8."""
    body = ids > 0
    # border: piksel bangunan yang jendelanya memuat nilai lain (bangunan lain atau latar)
    s = 2 * border_px + 1
    mx = maximum_filter(ids, size=s, mode="nearest")
    mn = minimum_filter(ids, size=s, mode="nearest")
    border = body & ((mx != ids) | (mn != ids))
    # contact: jendela memuat >= 2 id bangunan berbeda
    s = 2 * contact_px + 1
    nz = np.where(body, ids, BIG)
    mn_nz = minimum_filter(nz, size=s, mode="nearest")
    mx_nz = maximum_filter(ids, size=s, mode="nearest")
    contact = (mn_nz < BIG) & (mx_nz > 0) & (mn_nz != mx_nz)
    return np.stack([body, border, contact]).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Dataset U-Net bangunan v2 (body/border/contact)")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--building", required=True)
    ap.add_argument("--area", required=True)
    ap.add_argument("--split-field", default="split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile-px", type=int, default=1024)
    ap.add_argument("--min-cover", type=float, default=0.1)
    ap.add_argument("--min-piece-m2", type=float, default=2.0)
    ap.add_argument("--max-empty", type=float, default=0.3)
    ap.add_argument("--border-px", type=int, default=2, help="lebar cincin tepi (px, 0,1 m/px)")
    ap.add_argument("--contact-px", type=int, default=3, help="radius kontak antar bangunan (px)")
    ap.add_argument("--preview", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if os.path.exists(os.path.join(a.out, "dataset_info.json")) and not a.overwrite:
        sys.exit(f"Folder {a.out} sudah berisi dataset. Pakai --overwrite atau folder lain.")
    rng = random.Random(a.seed)
    t_start = time.time()
    side = a.tile_px * TARGET_GSD

    src = rasterio.open(a.ortho)
    ras, rinfo = open_resampled(src)
    gx, gy = rinfo["gsd_asli"]
    print(f"[ortho] {src.width}x{src.height} px, {src.count} band, {src.dtypes[0]}, "
          f"GSD asli {gx:.3f} x {gy:.3f} m, {src.crs.to_string()}")
    print(f"[ortho] {'di-resample ke ' + str(TARGET_GSD) + ' m (' + rinfo['resampling'] + ')' if rinfo['resampling'] else 'tidak di-resample'}")
    print(f"[mask] body + border {a.border_px} px + contact radius {a.contact_px} px")

    b = gpd.read_file(a.building)
    if b.crs is None:
        sys.exit("SHP bangunan tidak punya CRS.")
    b = b.to_crs(src.crs)
    b = b[b.geometry.notna() & ~b.geometry.is_empty].copy()
    b["geometry"] = b.geometry.make_valid()
    b = b.explode(index_parts=False)
    b = b[b.geom_type == "Polygon"].reset_index(drop=True)
    print(f"[bangunan] {len(b)} poligon")
    bgeoms = list(b.geometry.values)
    tree = STRtree(bgeoms)

    ar = gpd.read_file(a.area).to_crs(src.crs)
    if a.split_field not in ar.columns:
        sys.exit(f"Field '{a.split_field}' tidak ada di {a.area}.")
    ar["sp"] = ar[a.split_field].astype(str).str.strip().str.lower()
    bad = set(ar["sp"]) - set(SPLITS)
    if bad:
        sys.exit(f"Nilai split tidak dikenal: {bad}. Pakai train / valid / test.")
    areas = {sp: unary_union(list(ar.loc[ar.sp == sp].geometry.make_valid()))
             for sp in SPLITS if (ar.sp == sp).any()}
    for sp, g in areas.items():
        print(f"[area] {sp}: {g.area / 1e4:.2f} ha, {len(tree.query(g, predicate='intersects'))} bangunan bersinggungan")
    if "train" not in areas or "valid" not in areas:
        sys.exit("area_split harus punya minimal 'train' dan 'valid'.")

    info = dict(params=vars(a), gsd_asli=[gx, gy], target_gsd=TARGET_GSD, resampling=rinfo["resampling"],
                n_buildings=len(b), channels=["body", "border", "contact"], splits={})
    min_px = max(1, int(round(a.min_piece_m2 / TARGET_GSD ** 2)))

    for sp, area in areas.items():
        img_dir, msk_dir = os.path.join(a.out, sp, "images"), os.path.join(a.out, sp, "masks")
        prev_dir = os.path.join(a.out, "preview", sp)
        for d in (img_dir, msk_dir, prev_dir):
            os.makedirs(d, exist_ok=True)
        jobs = []
        for part in (list(area.geoms) if hasattr(area, "geoms") else [area]):
            for c in tile_grid(part, side):
                if c.intersection(part).area >= min(a.min_cover * side ** 2, 0.5 * part.area):
                    jobs.append(c)
        print(f"\n[{sp}] {len(jobs)} kandidat tile")
        st = dict(n_tiles=0, n_with_building=0, n_empty_kept=0, n_empty_seen=0,
                  body_px=0, contact_px=0, valid_px=0, read_error=0)
        empty_jobs, written = [], []
        t0 = time.time()

        def write_tile(name, rgb, m3, tt):
            prof = dict(driver="GTiff", width=a.tile_px, height=a.tile_px, crs=src.crs, transform=tt,
                        compress="lzw", tiled=True, blockxsize=256, blockysize=256, dtype="uint8")
            with rasterio.open(os.path.join(img_dir, name), "w", count=3, **prof) as f:
                f.write(np.moveaxis(rgb, -1, 0))
            with rasterio.open(os.path.join(msk_dir, name), "w", count=3, **prof) as f:
                f.write(m3)

        for k, c in enumerate(jobs, 1):
            region = c.intersection(area)
            win = from_bounds(*c.bounds, transform=ras.transform).round_offsets().round_lengths()
            win = Window(win.col_off, win.row_off, a.tile_px, a.tile_px)
            tt = ras.window_transform(win)
            try:
                rgb, valid = read_rgb(ras, win)
            except SystemExit:
                raise
            except Exception as e:
                st["read_error"] += 1
                print(f"  tile {k}: gagal dibaca, dilewati ({type(e).__name__}: {str(e)[:120]})")
                continue
            outside = geometry_mask([region], out_shape=valid.shape, transform=tt, invert=False)
            keep = valid & ~outside
            if keep.mean() < 0.01:
                continue
            rgb[~keep] = 0
            # poligon UTUH (tidak dipotong area) supaya border/contact tidak muncul di batas area
            shapes, iid = [], 0
            for j in tree.query(region, predicate="intersects"):
                g = bgeoms[int(j)]
                if g.intersection(region).area < a.min_piece_m2:
                    continue
                iid += 1
                shapes.append((g, iid))
            if shapes:
                ids = rasterize(shapes, out_shape=valid.shape, transform=tt, fill=0, dtype="int32")
                m3 = three_channel(ids, a.border_px, a.contact_px)
                m3[:, ~keep] = 0
                ids[~keep] = 0
                cnt = np.bincount(ids.ravel())
                small = np.flatnonzero((cnt < min_px) & (np.arange(len(cnt)) > 0))
                if len(small):
                    m3[:2, np.isin(ids, small)] = 0
            else:
                m3 = np.zeros((3, *valid.shape), np.uint8)
            if m3[0].any():
                st["n_tiles"] += 1
                st["n_with_building"] += 1
                name = f"{sp}_{st['n_tiles']:05d}.tif"
                write_tile(name, rgb, m3, tt)
                written.append(name)
                st["body_px"] += int(m3[0].sum())
                st["contact_px"] += int(m3[2].sum())
                st["valid_px"] += int(keep.sum())
            else:
                st["n_empty_seen"] += 1
                empty_jobs.append((win, region))
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"  {k}/{len(jobs)} tile, {el:.0f}s, sisa ±{el / k * (len(jobs) - k):.0f}s")

        n_keep = min(len(empty_jobs), int(a.max_empty * st["n_with_building"] / max(1e-6, 1 - a.max_empty)))
        rng.shuffle(empty_jobs)
        for win, region in empty_jobs[:n_keep]:
            tt = ras.window_transform(win)
            rgb, valid = read_rgb(ras, win)
            keep = valid & ~geometry_mask([region], out_shape=valid.shape, transform=tt, invert=False)
            rgb[~keep] = 0
            st["n_tiles"] += 1
            st["n_empty_kept"] += 1
            write_tile(f"{sp}_{st['n_tiles']:05d}.tif", rgb, np.zeros((3, *valid.shape), np.uint8), tt)
            st["valid_px"] += int(keep.sum())

        _previews(img_dir, msk_dir, prev_dir, written, a.preview, rng)
        st["body_fraction"] = round(st["body_px"] / max(1, st["valid_px"]), 4)
        st["contact_fraction"] = round(st["contact_px"] / max(1, st["valid_px"]), 4)
        info["splits"][sp] = st
        print(f"[{sp}] {st['n_tiles']} tile ({st['n_with_building']} berisi bangunan, "
              f"{st['n_empty_kept']} kosong dari {st['n_empty_seen']}), body {st['body_fraction']:.1%}, "
              f"contact {st['contact_fraction']:.2%}, {st['read_error']} tile gagal dibaca")
        if sp == "train":
            print(f"[{sp}] -> ±{st['n_tiles'] // 6} iterasi/epoch pada batch 6")

    info["seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(a.out, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"\nSelesai dalam {info['seconds']:.0f}s -> {a.out}")
    print(f"Cek preview di {os.path.join(a.out, 'preview')} (tepi bangunan kuning, contact merah)")


def _previews(img_dir, msk_dir, prev_dir, names, n, rng):
    # utamakan tile yang punya contact supaya garis pemisah bisa dicek
    with_c = []
    for name in names:
        with rasterio.open(os.path.join(msk_dir, name)) as f:
            if f.read(3).any():
                with_c.append(name)
    pick = rng.sample(with_c, min(n, len(with_c)))
    rest = [x for x in names if x not in set(pick)]
    pick += rng.sample(rest, min(n - len(pick), len(rest)))
    for name in pick:
        with rasterio.open(os.path.join(img_dir, name)) as f:
            rgb = np.moveaxis(f.read(), 0, -1).copy()
        with rasterio.open(os.path.join(msk_dir, name)) as f:
            body, contact = f.read(1).astype(bool), f.read(3).astype(bool)
        p = np.pad(body, 1, mode="edge")
        edge = body & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
        rgb[edge] = (255, 220, 0)
        rgb[contact] = (rgb[contact] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
        Image.fromarray(rgb).save(os.path.join(prev_dir, name.replace(".tif", ".jpg")), quality=90)


if __name__ == "__main__":
    main()
