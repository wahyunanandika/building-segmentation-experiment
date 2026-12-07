#!/usr/bin/env python3
"""
buat_dataset_unet.py
Dataset U-Net bangunan (format Open Cities: images/ + masks/ GeoTIFF dengan nama file sama)
dari ortho + SHP bangunan + area_split. Cara baca area_split (field `split` = train/valid/test),
reproject bangunan, make_valid, dan aturan crop di dalam area disalin dari buat_dataset_coco_v2.py.

Beda dengan dataset SAM3 v2 (mengikuti Open Cities):
  - Ortho di-resample ke 0,1 m/px (Open Cities: "resample to 0.1 m/pixel"); tile 1024 x 1024 px
    (= 102,4 m). Saat training, crop acak 768 diambil dari tile ini (train_transform_2/_4).
  - Nilai piksel mentah uint8, TANPA normalisasi min-max per crop.
  - Mask biner 0/1 (union semua bangunan), tanpa erosi (Open Cities juga biner).
    Opsi --gap-px N membuat celah N px di garis sentuh dua bangunan (default 0 = mati).
  - Piksel di luar area split (dan di luar ortho) diisi 0 di gambar dan mask, supaya tile
    train tidak "mengintip" area valid/test.

Output
  <out>/<split>/images/<split>_00001.tif   RGB uint8, ber-georeferensi
  <out>/<split>/masks/<split>_00001.tif    1 band uint8 (0/1), nama file sama
  <out>/preview/<split>/*.jpg              outline mask (kuning) untuk dicek
  <out>/dataset_info.json                  ringkasan + parameter

Contoh (Command Prompt, Python global):
  python buat_dataset_unet.py ^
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
from shapely.geometry import box as sbox
from shapely.ops import unary_union
from shapely.strtree import STRtree

from unet_common import TARGET_GSD, open_resampled, read_rgb

SPLITS = ("train", "valid", "test")


def tile_grid(part, side):
    """Grid tile persegi tanpa overlap yang menutup bounds `part` (sama gaya crop_grid v2)."""
    minx, miny, maxx, maxy = part.bounds
    boxes, y = [], miny
    while True:
        x = minx
        while True:
            boxes.append(sbox(x, y, x + side, y + side))
            if x + side >= maxx:
                break
            x += side
        if y + side >= maxy:
            break
        y += side
    return boxes


def gap_mask(ids, n):
    """Piksel bangunan yang bertetangga (8-arah) dengan bangunan LAIN dijadikan 0, diulang n kali."""
    out = ids.copy()
    for _ in range(n):
        p = np.pad(out, 1, mode="edge")
        touch = np.zeros(out.shape, bool)
        c = p[1:-1, 1:-1]
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                nb = p[dy:dy + out.shape[0], dx:dx + out.shape[1]]
                touch |= (c > 0) & (nb > 0) & (nb != c)
        out[touch] = 0
    return out


def main():
    ap = argparse.ArgumentParser(description="Dataset U-Net bangunan (gaya Open Cities)")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--building", required=True)
    ap.add_argument("--area", required=True)
    ap.add_argument("--split-field", default="split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile-px", type=int, default=1024)
    ap.add_argument("--min-cover", type=float, default=0.1,
                    help="minimal fraksi tile yang berada di dalam area split")
    ap.add_argument("--min-piece-m2", type=float, default=2.0,
                    help="potongan bangunan (setelah dipotong area) lebih kecil dari ini dibuang")
    ap.add_argument("--max-empty", type=float, default=0.3,
                    help="maksimal fraksi tile tanpa bangunan per split (contoh negatif: sawah, jalan)")
    ap.add_argument("--gap-px", type=int, default=0,
                    help="kikis N px di tiap sisi garis sentuh dua bangunan (celah total ±2N px; 0 = mati, sama Open Cities)")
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
    if rinfo["resampling"]:
        print(f"[ortho] di-resample ke {TARGET_GSD} m ({rinfo['resampling']}) -> {ras.width}x{ras.height} px")
    else:
        print(f"[ortho] sudah {TARGET_GSD} m, tidak di-resample")
    print(f"[tile] {a.tile_px} px = {side:.1f} m, gap antar bangunan {a.gap_px} px")

    # --- bangunan (sama dengan v2)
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

    # --- area per split (sama dengan v2)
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
        nb = len(tree.query(g, predicate="intersects"))
        print(f"[area] {sp}: {g.area / 1e4:.2f} ha, {nb} bangunan bersinggungan")
    if "train" not in areas or "valid" not in areas:
        sys.exit("area_split harus punya minimal 'train' dan 'valid'.")

    info = dict(params=vars(a), gsd_asli=[gx, gy], target_gsd=TARGET_GSD,
                resampling=rinfo["resampling"], n_buildings=len(b), splits={})
    min_px = max(1, int(round(a.min_piece_m2 / TARGET_GSD ** 2)))

    for sp, area in areas.items():
        img_dir = os.path.join(a.out, sp, "images")
        msk_dir = os.path.join(a.out, sp, "masks")
        prev_dir = os.path.join(a.out, "preview", sp)
        for d in (img_dir, msk_dir, prev_dir):
            os.makedirs(d, exist_ok=True)
        jobs = []
        for part in (list(area.geoms) if hasattr(area, "geoms") else [area]):
            for c in tile_grid(part, side):
                need = min(a.min_cover * side ** 2, 0.5 * part.area)
                if c.intersection(part).area >= need:
                    jobs.append(c)
        print(f"\n[{sp}] {len(jobs)} kandidat tile")

        st = dict(n_tiles=0, n_with_building=0, n_empty_kept=0, n_empty_seen=0,
                  building_px=0, valid_px=0, read_error=0)
        empty_jobs, written = [], []
        t0 = time.time()

        def write_tile(name, rgb, mask, tt):
            prof = dict(driver="GTiff", width=a.tile_px, height=a.tile_px, crs=src.crs,
                        transform=tt, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(os.path.join(img_dir, name), "w", count=3, dtype="uint8", **prof) as f:
                f.write(np.moveaxis(rgb, -1, 0))
            with rasterio.open(os.path.join(msk_dir, name), "w", count=1, dtype="uint8", **prof) as f:
                f.write(mask[None])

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
            shapes, iid = [], 0
            for j in tree.query(region, predicate="intersects"):
                g = bgeoms[int(j)].intersection(region)
                if g.is_empty or g.area < a.min_piece_m2:
                    continue
                iid += 1
                shapes.append((g, iid))
            if shapes:
                ids = rasterize(shapes, out_shape=valid.shape, transform=tt, fill=0, dtype="int32")
                ids[~keep] = 0
                if a.gap_px > 0:
                    ids = gap_mask(ids, a.gap_px)
                # buang potongan yang terlalu kecil setelah dipotong ortho/area
                cnt = np.bincount(ids.ravel())
                small = np.flatnonzero((cnt < min_px) & (np.arange(len(cnt)) > 0))
                if len(small):
                    ids[np.isin(ids, small)] = 0
                mask = (ids > 0).astype(np.uint8)
            else:
                mask = np.zeros(valid.shape, np.uint8)
            if mask.any():
                st["n_tiles"] += 1
                st["n_with_building"] += 1
                name = f"{sp}_{st['n_tiles']:05d}.tif"
                write_tile(name, rgb, mask, tt)
                written.append(name)
                st["building_px"] += int(mask.sum())
                st["valid_px"] += int(keep.sum())
            else:
                st["n_empty_seen"] += 1
                empty_jobs.append((win, region))
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"  {k}/{len(jobs)} tile, {el:.0f}s, sisa ±{el / k * (len(jobs) - k):.0f}s")

        # tile tanpa bangunan: maksimal max_empty dari total (dibaca ulang supaya hemat memori)
        n_keep = min(len(empty_jobs), int(a.max_empty * st["n_with_building"] / max(1e-6, 1 - a.max_empty)))
        rng.shuffle(empty_jobs)
        for win, region in empty_jobs[:n_keep]:
            tt = ras.window_transform(win)
            rgb, valid = read_rgb(ras, win)
            outside = geometry_mask([region], out_shape=valid.shape, transform=tt, invert=False)
            keep = valid & ~outside
            rgb[~keep] = 0
            st["n_tiles"] += 1
            st["n_empty_kept"] += 1
            name = f"{sp}_{st['n_tiles']:05d}.tif"
            write_tile(name, rgb, np.zeros(valid.shape, np.uint8), tt)
            st["valid_px"] += int(keep.sum())

        _previews(img_dir, msk_dir, prev_dir, written, a.preview, rng)
        frac = st["building_px"] / max(1, st["valid_px"])
        st["building_fraction"] = round(frac, 4)
        info["splits"][sp] = st
        print(f"[{sp}] {st['n_tiles']} tile ({st['n_with_building']} berisi bangunan, "
              f"{st['n_empty_kept']} kosong dari {st['n_empty_seen']}), "
              f"piksel bangunan {frac:.1%}, {st['read_error']} tile gagal dibaca")
        if sp == "train":
            it = st["n_tiles"] // 6
            print(f"[{sp}] -> ±{it} iterasi/epoch pada batch 6")

    info["seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(a.out, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"\nSelesai dalam {info['seconds']:.0f}s -> {a.out}")
    print(f"Cek preview di {os.path.join(a.out, 'preview')}")


def _previews(img_dir, msk_dir, prev_dir, names, n, rng):
    for name in rng.sample(names, min(n, len(names))):
        with rasterio.open(os.path.join(img_dir, name)) as f:
            rgb = np.moveaxis(f.read(), 0, -1).copy()
        with rasterio.open(os.path.join(msk_dir, name)) as f:
            m = f.read(1).astype(bool)
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        rgb[edge] = (255, 220, 0)
        Image.fromarray(rgb).save(os.path.join(prev_dir, name.replace(".tif", ".jpg")), quality=90)


if __name__ == "__main__":
    main()
