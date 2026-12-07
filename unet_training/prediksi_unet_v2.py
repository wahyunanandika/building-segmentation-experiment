#!/usr/bin/env python3
"""
prediksi_unet_v2.py
Turunan prediksi_unet.py (v1) untuk model 3 channel (train_unet_bangunan_v2.py).
Bagian prediksi SAMA dengan v1 (= Open Cities): resample 0,1 m, jendela 1024 / cut_edge 256,
jendela kosong dilewati, normalisasi GPUNorm, ensemble rata-rata sigmoid, TTA d4.

Yang berubah: SATU POLIGON PER BANGUNAN, termasuk rumah berdempetan (pola SpaceNet/TernausNetV2):
  1. body    = P(body) > --t-body
  2. seed    = P(body) > --t-seed  DAN  P(contact) < --t-contact  DAN  P(border) < --t-border
               (inti tiap bangunan, terputus di garis sentuh); seed < --min-seed-px dibuang.
               Bagian body yang tidak punya seed sama sekali dijadikan seed sendiri.
  3. watershed (OpenCV) dari seed, dibatasi di dalam body, dengan "tinggi" = max(P(border), P(contact)),
     jadi garis pemisah jatuh di garis sentuh yang diprediksi model.
  4. tiap label -> 1 poligon (field id, area_m2, score = rata-rata P(body)).
Wilayah besar diproses per potongan --chunk px dengan margin --margin px; bangunan disimpan
oleh potongan yang memuat titik tengahnya, jadi tidak ada duplikat di sambungan.

Output: <out>.gpkg (layer bangunan_unet) + <out>_prob.tif (3 band: body, border, contact; 1-255).

Contoh:
  python prediksi_unet_v2.py --ortho "<folder>\\jatinangor_clip.tif" ^
    --model "<folder>\\best.pth" ^
    --area "<folder>\\area_split.gpkg" --split test --tta ^
    --out "<folder>\\unet_v2_effb1_test.gpkg"
"""
import argparse
import math
import os
import sys
import time

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import geometry_mask, shapes
from rasterio.windows import Window, from_bounds
from scipy.ndimage import binary_erosion
from scipy.ndimage import label as nd_label
from scipy.ndimage import maximum_filter
from shapely.geometry import Point, shape
from shapely.geometry import box as sbox
from shapely.ops import unary_union

from prediksi_unet import d4_tta
from train_unet_bangunan_v2 import build_unet3
from unet_common import TARGET_GSD, normalize, open_resampled, read_rgb


def load_v2(path, device):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("classes") != 3:
        raise SystemExit(f"{path} bukan checkpoint 3 channel dari train_unet_bangunan_v2.py. "
                         "Untuk model biner pakai prediksi_unet.py.")
    m = build_unet3(ck["encoder"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck["encoder"]


class Ensemble3(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x):
        out = None
        for m in self.models:
            y = torch.sigmoid(m(x).float())
            out = y if out is None else out + y
        return out / len(self.models)


def instances(pb, pbr, pc, a):
    """pb/pbr/pc: probabilitas body/border/contact (H,W) float32 -> label int32 (0 = latar, 1..n bangunan)."""
    body = pb > a.t_body
    if not body.any():
        return np.zeros(pb.shape, np.int32), 0
    seed = body & (pb > a.t_seed) & (pc < a.t_contact) & (pbr < a.t_border)
    if a.seed_erode > 0:  # putus jembatan tipis antar seed (garis kontak yang tidak penuh)
        seed = binary_erosion(seed, iterations=a.seed_erode)
    lab, n = nd_label(seed)
    if n:
        cnt = np.bincount(lab.ravel())
        small = np.flatnonzero(cnt < a.min_seed_px)
        small = small[small > 0]
        if len(small):
            lab[np.isin(lab, small)] = 0
    # body tanpa seed -> seed sendiri (bangunan kecil yang seluruhnya tepi/kontak)
    comp, nc = nd_label(body)
    seeded = np.unique(comp[lab > 0])
    orphan = np.setdiff1d(np.arange(1, nc + 1), seeded)
    if len(orphan):
        om = np.isin(comp, orphan)
        olab, _ = nd_label(om)
        lab = np.where(om, olab + lab.max(), lab)
    n = int(lab.max())
    # watershed OpenCV hanya dari seed bangunan (2..); latar TIDAK dijadikan marker supaya tidak
    # "memakan" tepi bangunan. Hasil di luar body dibuang setelahnya.
    markers = np.zeros(pb.shape, np.int32)
    markers[lab > 0] = lab[lab > 0] + 1
    relief = (np.maximum(pbr, pc) * 255).astype(np.uint8)
    cv2.watershed(cv2.merge([relief, relief, relief]), markers)
    # piksel garis watershed (-1) di dalam body diberikan ke tetangga, supaya rumah dempet tetap rapat
    line = (markers == -1) & body
    if line.any():
        filled = maximum_filter(np.where(markers > 1, markers, 0), size=3)
        markers[line] = filled[line]
    out = np.where((markers > 1) & body, markers - 1, 0).astype(np.int32)
    return out, n


def main():
    ap = argparse.ArgumentParser(description="Prediksi U-Net v2 -> 1 poligon per bangunan")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--model", action="append", default=None, help="checkpoint v2; ulangi untuk ensemble")
    ap.add_argument("--out", required=True)
    ap.add_argument("--area", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--split-field", default="split")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--t-body", type=float, default=0.5)
    ap.add_argument("--t-seed", type=float, default=0.5)
    ap.add_argument("--t-contact", type=float, default=0.3)
    ap.add_argument("--t-border", type=float, default=0.5)
    ap.add_argument("--min-seed-px", type=int, default=20)
    ap.add_argument("--seed-erode", type=int, default=2,
                    help="kikis seed N px sebelum watershed (memutus jembatan tipis antar rumah dempet)")
    ap.add_argument("--from-prob", default=None,
                    help="lewati prediksi; pakai *_prob.tif yang sudah ada (untuk mencoba threshold cepat)")
    ap.add_argument("--min-area", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sample", type=int, default=1024)
    ap.add_argument("--cut-edge", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--margin", type=int, default=512, help="px; bangunan > ±margin*0,1 m bisa terpotong")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    half = (not a.fp32) and dev.type == "cuda"
    models, encs = [], []
    if a.from_prob:
        encs = [os.path.basename(p) for p in (a.model or [])] or ["dari prob"]
    else:
        if not a.model:
            sys.exit("--model wajib (kecuali memakai --from-prob).")
        for p in a.model:
            m, e = load_v2(p, dev)
            models.append(m)
            encs.append(e)
        model = Ensemble3(models).to(dev).eval()
        print("[model] " + ", ".join(encs))

    src = rasterio.open(a.ortho)
    ras, rinfo = open_resampled(src)
    region = None
    if a.area:
        ar = gpd.read_file(a.area).to_crs(src.crs)
        if a.split:
            if a.split_field not in ar.columns:
                sys.exit(f"Field '{a.split_field}' tidak ada di {a.area}.")
            ar = ar[ar[a.split_field].astype(str).str.strip().str.lower() == a.split.lower()]
            if ar.empty:
                sys.exit(f"Tidak ada area dengan {a.split_field} = {a.split}.")
        region = unary_union(list(ar.geometry.make_valid()))
        win = from_bounds(*region.bounds, transform=ras.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, ras.width, ras.height))
    else:
        win = Window(0, 0, ras.width, ras.height)
    W, H = int(win.width), int(win.height)
    ox, oy = int(win.col_off), int(win.row_off)
    out_tf = ras.window_transform(win)
    print(f"[wilayah] {W}x{H} px ({W * TARGET_GSD:.0f} x {H * TARGET_GSD:.0f} m)")

    # --- 1) probabilitas 3 channel (sama dengan v1, hanya 3 band)
    S, ce = a.sample, a.cut_edge
    step = S - 2 * ce
    blocks = [(x, y) for x in range(-ce, W + ce, step) for y in range(-ce, H + ce, step)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    if a.from_prob:
        prob_path = a.from_prob
        with rasterio.open(prob_path) as f:
            if f.count != 3 or f.crs != src.crs:
                sys.exit(f"{prob_path} bukan raster probabilitas 3 band dari ortho ini.")
            W, H = f.width, f.height
        print(f"[prob] memakai {prob_path}, prediksi dilewati")
    else:
        prob_path = os.path.splitext(a.out)[0] + "_prob.tif"
        _predict(a, model, ras, src, ox, oy, W, H, out_tf, prob_path, blocks, S, ce, step, dev, half)
    _postprocess(a, src, region, W, H, prob_path, encs, t0)


def _predict(a, model, ras, src, ox, oy, W, H, out_tf, prob_path, blocks, S, ce, step, dev, half):
    prof = dict(driver="GTiff", width=W, height=H, count=3, dtype="uint8", crs=src.crs, transform=out_tf,
                compress="lzw", tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_NEEDED", nodata=0)
    t0 = time.time()
    nb = math.ceil(len(blocks) / a.batch)
    with rasterio.open(prob_path, "w", **prof) as dst, torch.no_grad():
        dst.descriptions = ("body", "border", "contact")
        for bi in range(nb):
            data, keep_b = [], []
            for x, y in blocks[bi * a.batch:(bi + 1) * a.batch]:
                rgb, _ = read_rgb(ras, Window(ox + x, oy + y, S, S))
                if not np.all(rgb == 0):
                    data.append(np.moveaxis(rgb, -1, 0))
                    keep_b.append((x, y))
            if not data:
                continue
            xt = normalize(torch.from_numpy(np.stack(data)).float().to(dev))
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=half):
                pr = d4_tta(model, xt) if a.tta else model(xt)
            pr = pr.float().cpu().numpy()
            for (x, y), p in zip(keep_b, pr):
                wx, wy = x + ce, y + ce
                wh, ww = min(step, H - wy), min(step, W - wx)
                if wh <= 0 or ww <= 0:
                    continue
                q = np.clip(np.round(p[:, ce:ce + wh, ce:ce + ww] * 254) + 1, 1, 255).astype(np.uint8)
                dst.write(q, window=Window(wx, wy, ww, wh))
            if (bi + 1) % 20 == 0 or bi + 1 == nb:
                el = time.time() - t0
                print(f"  {bi + 1}/{nb} batch, {el:.0f}s, sisa ±{el / (bi + 1) * (nb - bi - 1):.0f}s", flush=True)


def _postprocess(a, src, region, W, H, prob_path, encs, t0):
    # --- 2) instance per potongan + margin; simpan bangunan yang titik tengahnya di inti potongan
    t1 = time.time()
    rows = []
    with rasterio.open(prob_path) as f:
        for cy in range(0, H, a.chunk):
            for cx in range(0, W, a.chunk):
                core = Window(cx, cy, min(a.chunk, W - cx), min(a.chunk, H - cy))
                x0, y0 = max(0, cx - a.margin), max(0, cy - a.margin)
                x1, y1 = min(W, cx + a.chunk + a.margin), min(H, cy + a.chunk + a.margin)
                w = Window(x0, y0, x1 - x0, y1 - y0)
                q = f.read(window=w).astype(np.float32)
                if not (q[0] > 0).any():
                    continue
                p = np.where(q > 0, (q - 1) / 254, 0)
                tf = f.window_transform(w)
                if region is not None:
                    outside = geometry_mask([region], out_shape=p.shape[1:], transform=tf, invert=False)
                    p[:, outside] = 0
                lab, _ = instances(p[0], p[1], p[2], a)
                if not lab.any():
                    continue
                ctf = f.window_transform(core)
                core_box = sbox(ctf.c, ctf.f + core.height * ctf.e, ctf.c + core.width * ctf.a, ctf.f)
                geoms = {}
                for gj, v in shapes(lab, mask=lab > 0, transform=tf):
                    geoms.setdefault(int(v), []).append(shape(gj))
                for v, parts in geoms.items():
                    g = unary_union(parts)
                    if g.geom_type == "MultiPolygon":  # ambil bagian terbesar
                        g = max(g.geoms, key=lambda s: s.area)
                    if g.area < a.min_area or not core_box.contains(Point(g.centroid.x, g.centroid.y)):
                        continue
                    score = float(p[0][lab == v].mean())
                    rows.append((g, score))
    gdf = gpd.GeoDataFrame({"score": [round(s, 3) for _, s in rows]}, geometry=[g for g, _ in rows], crs=src.crs)
    gdf.insert(0, "id", np.arange(1, len(gdf) + 1))
    gdf["area_m2"] = gdf.geometry.area.round(2)
    gdf["model"] = "v2 " + " + ".join(encs) + (" +TTA" if a.tta else "")
    gdf.to_file(a.out, driver="GPKG", layer="bangunan_unet")
    print(f"\n[hasil] {len(gdf)} bangunan (1 poligon per bangunan) -> {a.out}  ({time.time() - t1:.0f}s pasca-proses)")
    print(f"[hasil] probabilitas 3 band (body, border, contact) -> {prob_path}")
    print(f"Selesai dalam {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
