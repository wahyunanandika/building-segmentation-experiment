#!/usr/bin/env python3
"""
buat_dataset_coco_v2.py
Membuat dataset COCO (format Sompote/SAM3_LoRA) dari ortho + SHP bangunan + area split.
Turunan dari buat_dataset_coco.py (v1). Cara baca ortho, rasterisasi, RLE, dan aturan area SAMA
dengan v1; yang ditambah:

  1. --crop-m-range MIN MAX  (hanya split train)
     Ukuran crop diacak per crop antara MIN dan MAX meter (default 50-90 m), lalu trainer me-resize
     ke 1008 px. Model melihat GSD efektif ~5-9 cm/px, bukan satu skala saja.
     Pusat crop mengikuti grid dengan jarak --stride-m (default = --crop-m = 70 m).
     valid/test tetap 70 m tetap (sama dengan mode persil plugin).
  2. --erode-px N  (default 1, semua split)
     Mask tiap bangunan dikikis N piksel supaya ada celah antar bangunan yang berdempetan.
     Bangunan yang jadi terlalu kecil setelah dikikis memakai mask aslinya.
     0 = mati (sama dengan v1).
  3. --repeat-holes N  (default 3, hanya split train)
     Crop yang memuat bangunan dengan courtyard (interior ring >= --hole-min-m2) dimasukkan
     N kali ke daftar gambar (file .jpg tetap satu; augmentasi acak trainer membuat tiap
     pengulangan berbeda). 1 = mati.
  4. --overlap-train default 0 (v1: 0,25), supaya jumlah crop dan waktu per epoch turun.

Input sama dengan v1:
  --ortho     GeoTIFF ortho (RGB atau RGB+alpha)
  --building  SHP/GPKG bangunan (poligon, CRS bebas)
  --area      SHP/GPKG area dengan field split = train / valid / test
  --out       folder output (pakai folder BARU, mis. dataset_jatinangor_v2)

Output
  <out>/train, <out>/valid, <out>/test   -> *.jpg + _annotations.coco.json (kategori "building")
  <out>/preview/<split>/*.jpg            -> outline label (kuning) dari RLE yang benar-benar ditulis;
                                            sebagian preview train sengaja diambil dari crop ber-courtyard
  <out>/dataset_info.json                -> ringkasan + parameter

Contoh (Python global, Command Prompt):
  python buat_dataset_coco_v2.py ^
    --ortho "<folder>\\jatinangor_clip.tif" ^
    --building "<folder>\\building.shp" ^
    --area "<folder>\\area_split.gpkg" ^
    --out "<folder>"

Dependensi: numpy, rasterio, geopandas, shapely>=2, Pillow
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
from shapely.geometry import Polygon
from shapely.geometry import box as sbox
from shapely.ops import unary_union
from shapely.strtree import STRtree

SPLITS = ("train", "valid", "test")


# ---------------------------------------------------------------------------
def rle_encode(mask):
    """Mask biner (H,W) -> RLE COCO terkompresi. Identik dengan pycocotools.mask.encode."""
    h, w = mask.shape
    flat = np.asfortranarray(mask.astype(np.uint8)).ravel(order="F")
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        runs = [0] + runs
    out = []
    for i, x in enumerate(runs):
        x = int(x)
        if i > 2:
            x -= int(runs[i - 2])
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return {"counts": "".join(out), "size": [int(h), int(w)]}


def crop_grid(part, side, overlap):
    """Grid crop persegi tetap (sama dengan v1)."""
    minx, miny, maxx, maxy = part.bounds
    step = side * (1 - overlap)
    boxes, y = [], miny
    while True:
        x = minx
        while True:
            boxes.append(sbox(x, y, x + side, y + side))
            if x + side >= maxx:
                break
            x += step
        if y + side >= maxy:
            break
        y += step
    return boxes


def crop_grid_multiscale(part, stride, smin, smax, rng):
    """Pusat crop di grid berjarak `stride`; sisi tiap crop diacak seragam di [smin, smax]."""
    minx, miny, maxx, maxy = part.bounds
    boxes, y = [], miny
    while True:
        x = minx
        while True:
            cx, cy = x + stride / 2, y + stride / 2
            s = rng.uniform(smin, smax)
            boxes.append(sbox(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2))
            if x + stride >= maxx:
                break
            x += stride
        if y + stride >= maxy:
            break
        y += stride
    return boxes


def read_like_plugin(ds, bounds, cap, pad=False):
    """Sama dengan v1 (cara baca GeoOSAM / algoritma 4 plugin): band 1-3 uint8, diperkecil lewat
    out_shape kalau sisi > cap, lalu normalisasi min-max. Juga mengembalikan mask alpha."""
    win = from_bounds(*bounds, transform=ds.transform)
    if pad:
        win = win.round_offsets().round_lengths()
    else:
        win = win.intersection(Window(0, 0, ds.width, ds.height))
    bands = [1, 2, 3] if ds.count >= 3 else [1, 1, 1]
    scale, shape = 1.0, None
    if win.width > cap or win.height > cap:
        scale = min(cap / win.width, cap / win.height)
        shape = (int(win.height * scale), int(win.width * scale))
    kw = dict(window=win, out_dtype=np.uint8, boundless=pad, fill_value=0)
    if not pad:
        kw.pop("boundless"), kw.pop("fill_value")
    if shape:
        arr = ds.read(bands, out_shape=(3, *shape), **kw)
    else:
        arr = ds.read(bands, **kw)
    arr = np.moveaxis(arr, 0, -1)
    if arr.max() > arr.min():
        lo, hi = arr.min(), arr.max()
        arr = ((arr.astype(np.float32) - lo) / (hi - lo) * 255).astype(np.uint8)
    else:
        arr = np.zeros_like(arr, dtype=np.uint8)
    valid = np.ones(arr.shape[:2], bool)
    if ds.count >= 4:  # band 4 = alpha (0 = di luar potongan ortho)
        a = ds.read(4, out_shape=arr.shape[:2], **kw) if shape else ds.read(4, **kw)
        valid = a > 0
    tt = ds.window_transform(win)
    if scale < 1.0:
        tt = tt * rasterio.Affine.scale(1 / scale)
    return np.ascontiguousarray(arr), valid, tt


def erode(mask, n):
    """Erosi biner 3x3 sebanyak n kali. Tepi gambar tidak dikikis (padding 'edge'),
    jadi bangunan yang terpotong tepi crop tetap menempel ke tepi."""
    m = mask.astype(bool)
    for _ in range(n):
        p = np.pad(m, 1, mode="edge")
        m = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
             & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:])
    return m.astype(np.uint8)


def has_courtyard(g, min_m2):
    """True kalau potongan bangunan (dalam crop) punya interior ring dengan luas >= min_m2."""
    for p in getattr(g, "geoms", [g]):
        if p.geom_type != "Polygon":
            continue
        for ring in p.interiors:
            if Polygon(ring).area >= min_m2:
                return True
    return False


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Dataset COCO v2 untuk fine-tune SAM3 (SAM3_LoRA)")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--building", required=True)
    ap.add_argument("--area", required=True)
    ap.add_argument("--split-field", default="split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop-m", type=float, default=70.0,
                    help="sisi crop valid/test (dan train kalau --crop-m-range dimatikan)")
    ap.add_argument("--crop-m-range", type=float, nargs=2, default=[50.0, 90.0], metavar=("MIN", "MAX"),
                    help="sisi crop train diacak di rentang ini (meter). Samakan MIN=MAX untuk mematikan")
    ap.add_argument("--stride-m", type=float, default=None,
                    help="jarak pusat crop train (meter, default = --crop-m)")
    ap.add_argument("--cap-px", type=int, default=1024)
    ap.add_argument("--overlap-train", type=float, default=0.0,
                    help="hanya dipakai kalau crop train tidak diacak (MIN=MAX)")
    ap.add_argument("--overlap-eval", type=float, default=0.0)
    ap.add_argument("--min-piece-m2", type=float, default=2.0)
    ap.add_argument("--min-cover", type=float, default=0.2,
                    help="minimal fraksi crop yang berada di dalam area")
    ap.add_argument("--max-empty", type=float, default=0.10,
                    help="maksimal fraksi gambar tanpa bangunan per split")
    ap.add_argument("--erode-px", type=int, default=1, help="kikis mask tiap bangunan N piksel (0 = mati)")
    ap.add_argument("--repeat-holes", type=int, default=3,
                    help="crop train ber-courtyard dimasukkan N kali (1 = mati)")
    ap.add_argument("--hole-min-m2", type=float, default=1.0,
                    help="luas minimal interior ring yang dihitung sebagai courtyard")
    ap.add_argument("--preview", type=int, default=10)
    ap.add_argument("--pad-square", action="store_true",
                    help="crop di tepi ortho dibuat persegi penuh (luar ortho hitam), bukan dipotong")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    smin, smax = sorted(a.crop_m_range)
    multiscale = smax > smin
    stride = a.stride_m or a.crop_m
    if smin <= 0 or a.erode_px < 0 or a.repeat_holes < 1:
        sys.exit("Nilai --crop-m-range harus > 0, --erode-px >= 0, --repeat-holes >= 1.")

    if os.path.exists(os.path.join(a.out, "train", "_annotations.coco.json")) and not a.overwrite:
        sys.exit(f"Folder {a.out} sudah berisi dataset. Pakai --overwrite atau folder lain.")
    rng = random.Random(a.seed)
    t_start = time.time()

    ds = rasterio.open(a.ortho)
    if ds.crs is None or not ds.crs.is_projected:
        sys.exit("Ortho harus ber-CRS projected (meter).")
    gsd = abs(ds.transform.a)
    print(f"[ortho] {ds.width}x{ds.height} px, {ds.count} band, GSD {gsd:.3f} m, {ds.crs.to_string()}")
    if multiscale:
        print(f"[train] crop acak {smin:.0f}-{smax:.0f} m, pusat tiap {stride:.0f} m "
              f"(= {smin / gsd:.0f}-{smax / gsd:.0f} px sebelum batas {a.cap_px} px)")
    print(f"[mask] erosi {a.erode_px} px, courtyard x{a.repeat_holes} di train")

    # --- bangunan: reproject ke CRS ortho, perbaiki geometri, pecah multipart
    b = gpd.read_file(a.building)
    if b.crs is None:
        sys.exit("SHP bangunan tidak punya CRS.")
    b = b.to_crs(ds.crs)
    b = b[b.geometry.notna() & ~b.geometry.is_empty].copy()
    b["geometry"] = b.geometry.make_valid()
    n_multi = int((b.geometry.apply(lambda g: len(getattr(g, "geoms", [g]))) > 1).sum())
    b = b.explode(index_parts=False)
    b = b[b.geom_type == "Polygon"].reset_index(drop=True)
    n_ring = int(b.geometry.apply(lambda p: len(p.interiors) > 0).sum())
    print(f"[bangunan] {len(b)} poligon (dari {n_multi} fitur multipart yang dipecah), "
          f"{n_ring} punya interior ring")
    bgeoms = list(b.geometry.values)
    tree = STRtree(bgeoms)

    # --- area per split
    ar = gpd.read_file(a.area).to_crs(ds.crs)
    if a.split_field not in ar.columns:
        sys.exit(f"Field '{a.split_field}' tidak ada di {a.area}.")
    ar["sp"] = ar[a.split_field].astype(str).str.strip().str.lower()
    bad = set(ar["sp"]) - set(SPLITS)
    if bad:
        sys.exit(f"Nilai split tidak dikenal: {bad}. Pakai train / valid / test.")
    areas = {sp: unary_union(list(ar.loc[ar.sp == sp].geometry.make_valid()))
             for sp in SPLITS if (ar.sp == sp).any()}
    print("[area] " + ", ".join(f"{sp}: {g.area / 1e4:.2f} ha" for sp, g in areas.items()))

    info = dict(params=vars(a), gsd_m=gsd, splits={})
    min_px_native = max(1, int(round(a.min_piece_m2 / gsd ** 2)))

    for sp, area in areas.items():
        out_dir = os.path.join(a.out, sp)
        prev_dir = os.path.join(a.out, "preview", sp)
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(prev_dir, exist_ok=True)
        is_train = sp == "train"
        jobs = []
        for part in (list(area.geoms) if hasattr(area, "geoms") else [area]):
            if is_train and multiscale:
                cands = crop_grid_multiscale(part, stride, smin, smax, rng)
            else:
                ov = a.overlap_train if is_train else a.overlap_eval
                cands = crop_grid(part, a.crop_m, ov)
            for c in cands:
                side = c.bounds[2] - c.bounds[0]
                need = min(a.min_cover * side ** 2, 0.5 * part.area)
                if c.intersection(part).area >= need:
                    jobs.append(c)
        if is_train and multiscale:
            print(f"\n[{sp}] {len(jobs)} kandidat crop {smin:.0f}-{smax:.0f} m (pusat tiap {stride:.0f} m)")
        else:
            ov = a.overlap_train if is_train else a.overlap_eval
            print(f"\n[{sp}] {len(jobs)} kandidat crop {a.crop_m:.0f} m (overlap {ov:.0%})")

        images, anns, empty_imgs = [], [], []
        n_empty_seen = 0
        empty_cap = int(a.max_empty / max(1e-6, 1 - a.max_empty) * len(jobs)) + 1
        st = dict(read_error=0, pieces_dropped_small=0, erode_kept_original=0,
                  hole_images=0, extra_records_from_repeat=0, n_files=0, n_images=0)
        t0 = time.time()
        for k, c in enumerate(jobs, 1):
            region = c.intersection(area)
            try:
                rgb, valid, tt = read_like_plugin(ds, c.bounds, a.cap_px, a.pad_square)
            except Exception as e:
                st["read_error"] += 1
                print(f"  crop {k}: gagal dibaca, dilewati ({type(e).__name__}: {str(e)[:120]})")
                continue
            h, w = rgb.shape[:2]
            px_m = abs(tt.a)  # ukuran piksel crop ini (bisa > GSD kalau crop diperkecil ke cap-px)
            min_px = max(1, int(round(a.min_piece_m2 / px_m ** 2))) if px_m > gsd else min_px_native
            outside = geometry_mask([region], out_shape=(h, w), transform=tt, invert=False)
            keep = valid & ~outside
            if keep.mean() < 0.01:
                continue
            rgb = rgb.copy()
            rgb[~keep] = 0
            img_anns, prev_geoms, hole = [], [], False
            for j in tree.query(region, predicate="intersects"):
                g = bgeoms[int(j)].intersection(region)
                if g.is_empty or g.area < a.min_piece_m2:
                    if not g.is_empty:
                        st["pieces_dropped_small"] += 1
                    continue
                m = rasterize([(g, 1)], out_shape=(h, w), transform=tt, fill=0, dtype="uint8")
                m &= keep.astype(np.uint8)
                if int(m.sum()) < min_px:
                    st["pieces_dropped_small"] += 1
                    continue
                if a.erode_px > 0:
                    me = erode(m, a.erode_px)
                    if int(me.sum()) >= min_px:
                        m = me
                    else:
                        st["erode_kept_original"] += 1
                npx = int(m.sum())
                ys, xs = np.nonzero(m)
                x0, y0 = int(xs.min()), int(ys.min())
                img_anns.append(dict(category_id=1, iscrowd=0, segmentation=rle_encode(m), area=npx,
                                     bbox=[x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1]))
                prev_geoms.append(g)
                if not hole and has_courtyard(g, a.hole_min_m2):
                    hole = True
            rep = a.repeat_holes if (is_train and hole) else 1
            item = (rgb, img_anns, prev_geoms, tt, rep, hole)
            if img_anns:
                images.append(item)
            else:  # reservoir sampling supaya crop kosong tidak menumpuk di memori
                n_empty_seen += 1
                if len(empty_imgs) < empty_cap:
                    empty_imgs.append(item)
                else:
                    r = rng.randrange(n_empty_seen)
                    if r < empty_cap:
                        empty_imgs[r] = item
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"  {k}/{len(jobs)} crop, {el:.0f}s, sisa ±{el / k * (len(jobs) - k):.0f}s")
            if len(images) >= 64:
                _flush(images, out_dir, sp, anns, st)
        # crop kosong: maksimal max_empty dari total gambar
        n_with = st.get("n_files", 0) + len(images)
        n_empty_keep = min(len(empty_imgs), int(a.max_empty * n_with / max(1e-6, 1 - a.max_empty)))
        rng.shuffle(empty_imgs)
        st["empty_available"], st["empty_kept"] = n_empty_seen, n_empty_keep
        images += empty_imgs[:n_empty_keep]
        _flush(images, out_dir, sp, anns, st)

        coco = dict(images=st.pop("_img_records"), annotations=anns,
                    categories=[{"id": 1, "name": "building", "supercategory": "building"}])
        with open(os.path.join(out_dir, "_annotations.coco.json"), "w") as f:
            json.dump(coco, f)
        _previews(out_dir, prev_dir, coco, a.preview, rng, st.pop("_hole_ids", []))
        st["n_annotations"] = len(anns)
        info["splits"][sp] = st
        print(f"[{sp}] {st['n_files']} file gambar, {st['n_images']} entri COCO "
              f"(+{st['extra_records_from_repeat']} dari pengulangan {st['hole_images']} crop ber-courtyard), "
              f"{n_empty_keep} tanpa bangunan, {len(anns)} anotasi, "
              f"{st['pieces_dropped_small']} potongan < {a.min_piece_m2} m2 dibuang, "
              f"{st['erode_kept_original']} bangunan kecil tidak dikikis, {st['read_error']} crop gagal dibaca")

    info["seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(a.out, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"\nSelesai dalam {info['seconds']:.0f}s -> {a.out}")
    print(f"Cek preview di {os.path.join(a.out, 'preview')}")


def _flush(items, out_dir, sp, anns, st):
    """Tulis gambar ke disk dan pindahkan anotasinya ke list global.
    Item dengan rep > 1 ditulis sekali sebagai file, tapi dicatat rep kali di COCO."""
    recs = st.setdefault("_img_records", [])
    hole_ids = st.setdefault("_hole_ids", [])
    for rgb, img_anns, _, _, rep, hole in items:
        st["n_files"] = st.get("n_files", 0) + 1
        fname = f"{sp}_{st['n_files']:05d}.jpg"
        Image.fromarray(rgb).save(os.path.join(out_dir, fname), quality=95)
        h, w = rgb.shape[:2]
        if hole:
            st["hole_images"] += 1
        for r in range(rep):
            img_id = len(recs) + 1
            recs.append(dict(id=img_id, file_name=fname, width=int(w), height=int(h)))
            for an in img_anns:
                anns.append(dict(an, id=len(anns) + 1, image_id=img_id))
            if r == 0 and hole:
                hole_ids.append(img_id)
            if r > 0:
                st["extra_records_from_repeat"] += 1
    st["n_images"] = len(recs)
    items.clear()


def _previews(out_dir, prev_dir, coco, n, rng, hole_ids):
    """Outline label dari RLE yang ditulis. Separuh preview diambil dari crop ber-courtyard
    (kalau ada) supaya hole bisa dicek."""
    if n <= 0 or not coco["images"]:
        return
    by_img = {}
    for an in coco["annotations"]:
        by_img.setdefault(an["image_id"], []).append(an)
    seen, with_b = set(), []
    for im in coco["images"]:  # satu entri per file (pengulangan tidak dipreview dua kali)
        if im["id"] in by_img and im["file_name"] not in seen:
            seen.add(im["file_name"])
            with_b.append(im)
    hole_set = set(hole_ids)
    holes = [im for im in with_b if im["id"] in hole_set]
    pick = rng.sample(holes, min(n // 2, len(holes)))
    rest = [im for im in with_b if im["id"] not in hole_set]
    pick += rng.sample(rest, min(n - len(pick), len(rest)))
    for im in pick:
        base = Image.open(os.path.join(out_dir, im["file_name"])).convert("RGB")
        over = np.array(base)
        for an in by_img[im["id"]]:
            m = _rle_decode(an["segmentation"])
            edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
            over[edge] = (255, 220, 0)
        tag = "courtyard_" if im["id"] in hole_set else ""
        Image.fromarray(over).save(os.path.join(prev_dir, tag + im["file_name"]), quality=90)


def _rle_decode(rle):
    h, w = rle["size"]
    s, cnts, p = rle["counts"], [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    flat = np.zeros(h * w, bool)
    pos, val = 0, False
    for c in cnts:
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape((w, h)).T


if __name__ == "__main__":
    main()
