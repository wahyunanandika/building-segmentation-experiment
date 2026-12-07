#!/usr/bin/env python3
"""
buat_dataset_unet_v3.py
Turunan buat_dataset_unet_v2.py. Ortho (resample 0,1 m), bangunan, area_split, grid tile 1024 px,
mask 3 channel (body / border / contact), tile kosong, pengisian 0 di luar area, dan urutan angka
acak SAMA dengan v2. Dengan seed dan input yang sama, tile yang terpilih identik dengan dataset v2;
bedanya hanya ada tambahan tile nDSM. Jadi perbandingan model v2 (RGB) vs v3 (RGB + nDSM) adil.

Yang baru:
  --ndsm   raster nDSM (meter), mis. ndsm_10cm.tif hasil Raster Calculator QGIS (DSM - DTM).
           Kalau grid-nya sama persis dengan ortho (CRS, transform, ukuran), dibaca langsung tanpa
           resample. Kalau beda, di-resample bilinear ke grid ortho 0,1 m (dilaporkan).
  Tile nDSM disimpan float32 dalam METER apa adanya (tidak dinormalisasi). Normalisasi diputuskan
  di script training, supaya bisa diganti tanpa membuat ulang dataset.
  Piksel nDSM nodata dan piksel di luar area split diisi 0 (sama dengan RGB yang diisi 0).

Dasar memasukkan nDSM sebagai band ke-4 (early fusion): Buyukdemircioglu dkk. 2022, ISPRS Annals
V-2-2022, 211-218 (true ortho 0,1 m + nDSM = DSM - DTM, U-Net/LinkNet, RGB vs RGB+nDSM).

Output
  <out>/<split>/images/<split>_00001.tif   RGB uint8 (sama dengan v2)
  <out>/<split>/masks/<split>_00001.tif    3 band uint8: body, border, contact (sama dengan v2)
  <out>/<split>/ndsm/<split>_00001.tif     1 band float32, meter
  <out>/preview/<split>/*.jpg              kiri: RGB + tepi body kuning + contact merah;
                                           kanan: nDSM 0-12 m + tepi body putih
  <out>/dataset_info.json                  ringkasan + statistik nDSM per split

Contoh:
  python buat_dataset_unet_v3.py ^
    --ortho "<folder>\\jatinangor_clip.tif" ^
    --ndsm  "<folder>\\ndsm_10cm.tif" ^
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
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds
from shapely.ops import unary_union
from shapely.strtree import STRtree

from buat_dataset_unet import SPLITS, tile_grid
from buat_dataset_unet_v2 import three_channel
from unet_common import TARGET_GSD, open_resampled, read_rgb

ND_FILL = -32767.0
H_BINS = np.arange(0.0, 60.0001, 0.1)  # histogram nDSM 0-60 m per 0,1 m (untuk median di laporan)


# ---------------------------------------------------------------------------
# nDSM di grid ortho
# ---------------------------------------------------------------------------
def open_ndsm(path, ras):
    """Kembalikan (raster nDSM di grid `ras`, info). Tanpa resample kalau grid-nya sudah sama."""
    nds = rasterio.open(path)
    same = (nds.crs == ras.crs and nds.width == ras.width and nds.height == ras.height
            and all(abs(p - q) < 1e-6 for p, q in zip(nds.transform[:6], ras.transform[:6])))
    info = dict(path=path, size=[nds.width, nds.height], res=[abs(nds.transform.a), abs(nds.transform.e)],
                dtype=nds.dtypes[0], nodata=nds.nodata, grid_sama_ortho=bool(same))
    if same:
        return nds, info
    vrt = WarpedVRT(nds, crs=ras.crs, transform=ras.transform, width=ras.width, height=ras.height,
                    resampling=Resampling.bilinear, src_nodata=nds.nodata, nodata=ND_FILL, dtype="float32")
    return vrt, info


def read_ndsm(nras, window):
    """Baca nDSM float32 (H,W); NaN untuk nodata dan di luar raster (boundless manual seperti read_rgb)."""
    h, w = int(window.height), int(window.width)
    out = np.full((h, w), np.nan, np.float32)
    c0, r0 = int(window.col_off), int(window.row_off)
    ic0, ir0 = max(c0, 0), max(r0, 0)
    ic1, ir1 = min(c0 + w, nras.width), min(r0 + h, nras.height)
    if ic1 <= ic0 or ir1 <= ir0:
        return out
    inner = Window(ic0, ir0, ic1 - ic0, ir1 - ir0)
    part = nras.read(1, window=inner).astype(np.float32)
    nd = nras.nodata
    bad = ~np.isfinite(part) | (part < -1e30) | (part > 1e30)
    if nd is not None and np.isfinite(nd):
        bad |= part == np.float32(nd)
    bad |= part <= ND_FILL + 1
    part[bad] = np.nan
    out[ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0] = part
    return out


def main():
    ap = argparse.ArgumentParser(description="Dataset U-Net bangunan v3 (RGB + nDSM, mask body/border/contact)")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--ndsm", required=True, help="nDSM dalam meter (mis. ndsm_10cm.tif)")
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

    nras, ninfo = open_ndsm(a.ndsm, ras)
    print(f"[ndsm] {os.path.basename(a.ndsm)}: {ninfo['size'][0]}x{ninfo['size'][1]} px, "
          f"{ninfo['res'][0]:.3f} m, {ninfo['dtype']}, nodata={ninfo['nodata']}")
    if ninfo["grid_sama_ortho"]:
        print("[ndsm] grid sama persis dengan ortho: dibaca langsung, tanpa resample")
    else:
        print("[ndsm] grid BEDA dengan ortho: di-resample bilinear ke grid ortho 0,1 m")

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
                n_buildings=len(b), channels=["body", "border", "contact"], input_channels=["R", "G", "B", "nDSM_m"],
                ndsm=ninfo, splits={})
    min_px = max(1, int(round(a.min_piece_m2 / TARGET_GSD ** 2)))

    for sp, area in areas.items():
        img_dir, msk_dir = os.path.join(a.out, sp, "images"), os.path.join(a.out, sp, "masks")
        nd_dir = os.path.join(a.out, sp, "ndsm")
        prev_dir = os.path.join(a.out, "preview", sp)
        for d in (img_dir, msk_dir, nd_dir, prev_dir):
            os.makedirs(d, exist_ok=True)
        jobs = []
        for part in (list(area.geoms) if hasattr(area, "geoms") else [area]):
            for c in tile_grid(part, side):
                if c.intersection(part).area >= min(a.min_cover * side ** 2, 0.5 * part.area):
                    jobs.append(c)
        print(f"\n[{sp}] {len(jobs)} kandidat tile")
        st = dict(n_tiles=0, n_with_building=0, n_empty_kept=0, n_empty_seen=0,
                  body_px=0, contact_px=0, valid_px=0, read_error=0,
                  ndsm_nodata_px=0, ndsm_neg_px=0)
        h_body = np.zeros(len(H_BINS) - 1, np.int64)
        h_bg = np.zeros(len(H_BINS) - 1, np.int64)
        empty_jobs, written = [], []
        t0 = time.time()

        def write_tile(name, rgb, m3, nd, tt):
            prof = dict(driver="GTiff", width=a.tile_px, height=a.tile_px, crs=src.crs, transform=tt,
                        compress="lzw", tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(os.path.join(img_dir, name), "w", count=3, dtype="uint8", **prof) as f:
                f.write(np.moveaxis(rgb, -1, 0))
            with rasterio.open(os.path.join(msk_dir, name), "w", count=3, dtype="uint8", **prof) as f:
                f.write(m3)
            with rasterio.open(os.path.join(nd_dir, name), "w", count=1, dtype="float32",
                               predictor=3, **{k: v for k, v in prof.items() if k != "compress"},
                               compress="deflate") as f:
                f.write(nd[None])

        def ndsm_tile(win, keep, body):
            nd = read_ndsm(nras, win)
            fin = np.isfinite(nd)
            st["ndsm_nodata_px"] += int((keep & ~fin).sum())
            st["ndsm_neg_px"] += int((keep & fin & (nd < 0)).sum())
            ok = keep & fin
            if body is not None:
                h_body[:] += np.histogram(np.clip(nd[ok & body], 0, 59.99), H_BINS)[0]
                h_bg[:] += np.histogram(np.clip(nd[ok & ~body], 0, 59.99), H_BINS)[0]
            else:
                h_bg[:] += np.histogram(np.clip(nd[ok], 0, 59.99), H_BINS)[0]
            nd = np.where(ok, nd, 0.0).astype(np.float32)
            return nd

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
                nd = ndsm_tile(win, keep, m3[0].astype(bool))
                write_tile(name, rgb, m3, nd, tt)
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
            nd = ndsm_tile(win, keep, None)
            write_tile(f"{sp}_{st['n_tiles']:05d}.tif", rgb, np.zeros((3, *valid.shape), np.uint8), nd, tt)
            st["valid_px"] += int(keep.sum())

        _previews(img_dir, msk_dir, nd_dir, prev_dir, written, a.preview, rng)
        st["body_fraction"] = round(st["body_px"] / max(1, st["valid_px"]), 4)
        st["contact_fraction"] = round(st["contact_px"] / max(1, st["valid_px"]), 4)
        st["ndsm_nodata_fraction"] = round(st["ndsm_nodata_px"] / max(1, st["valid_px"]), 4)
        st["ndsm_negatif_fraction"] = round(st["ndsm_neg_px"] / max(1, st["valid_px"]), 4)
        st["ndsm_median_body_m"] = _hist_median(h_body)
        st["ndsm_median_bukan_body_m"] = _hist_median(h_bg)
        st["ndsm_body_lt_1_5m_fraction"] = _hist_frac_below(h_body, 1.5)
        info["splits"][sp] = st
        print(f"[{sp}] {st['n_tiles']} tile ({st['n_with_building']} berisi bangunan, "
              f"{st['n_empty_kept']} kosong dari {st['n_empty_seen']}), body {st['body_fraction']:.1%}, "
              f"contact {st['contact_fraction']:.2%}, {st['read_error']} tile gagal dibaca")
        print(f"[{sp}] nDSM: nodata {st['ndsm_nodata_fraction']:.2%} (diisi 0), negatif {st['ndsm_negatif_fraction']:.2%}, "
              f"median di label {st['ndsm_median_body_m']} m, di luar label {st['ndsm_median_bukan_body_m']} m, "
              f"label < 1,5 m {st['ndsm_body_lt_1_5m_fraction']} (label OBIA: angka ini hanya gambaran kasar)")
        if sp == "train":
            print(f"[{sp}] -> ±{st['n_tiles'] // 6} iterasi/epoch pada batch 6")

    info["seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(a.out, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"\nSelesai dalam {info['seconds']:.0f}s -> {a.out}")
    print(f"Cek preview di {os.path.join(a.out, 'preview')} (kiri RGB+label, kanan nDSM 0-12 m + tepi label putih)")


def _hist_median(h):
    c = np.cumsum(h)
    if c[-1] == 0:
        return None
    i = int(np.searchsorted(c, 0.5 * c[-1]))
    return round(float((H_BINS[i] + H_BINS[i + 1]) / 2), 2)


def _hist_frac_below(h, x):
    tot = h.sum()
    if tot == 0:
        return None
    return round(float(h[: int(round(x / 0.1))].sum() / tot), 4)


COLS = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], np.float32)


def _colorize(v, vmax=12.0):
    t = np.clip(v / vmax, 0, 1) * (len(COLS) - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(COLS) - 1)
    f = (t - i0)[..., None]
    return (COLS[i0] * (1 - f) + COLS[i1] * f).astype(np.uint8)


def _previews(img_dir, msk_dir, nd_dir, prev_dir, names, n, rng):
    # pemilihan tile SAMA dengan v2 (urutan rng.sample dijaga) supaya tile kosong di split berikutnya identik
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
        with rasterio.open(os.path.join(nd_dir, name)) as f:
            nd = f.read(1)
        p = np.pad(body, 1, mode="edge")
        edge = body & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
        left = rgb.copy()
        left[edge] = (255, 220, 0)
        left[contact] = (left[contact] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
        right = _colorize(nd)
        right[edge] = (255, 255, 255)
        Image.fromarray(np.concatenate([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right], 1)).save(
            os.path.join(prev_dir, name.replace(".tif", ".jpg")), quality=90)


if __name__ == "__main__":
    main()
