#!/usr/bin/env python3
"""
prediksi_unet.py
Prediksi bangunan dari ortho dengan satu model atau ensemble U-Net, lalu ekspor ke GPKG untuk
dievaluasi di plugin bangunan_benchmark (algoritma 3).

Logika disalin dari Open Cities (qubvel, MIT):
  src/predict_tif.py         EnsembleModel (rata-rata output sigmoid), TTA d4 (8 flip/rotasi, mean)
  src/training/predictor.py  jendela 1024 px, cut_edge 256 (step 512), baca boundless,
                             jendela yang seluruhnya 0 dilewati, threshold round (> 0,5)
  src/training/runner.py     normalisasi GPUNormRunner
Input di-resample ke 0,1 m secara virtual (sama persis dengan buat_dataset_unet.py).

Model ditulis sebagai --model PATH (checkpoint hasil train_unet_bangunan.py) atau
--model ENCODER=PATH (checkpoint Open Cities, mis. efficientnet-b1=...\\best.pth).

Contoh: benchmark Open Cities (ensemble 2 model) di area test Jatinangor
  python prediksi_unet.py --ortho "<folder>\\jatinangor_clip.tif" ^
    --model "efficientnet-b1=<folder>\\best.pth" ^
    --model "se_resnext50_32x4d=<folder>\\best.pth" ^
    --area "<folder>\\area_split.gpkg" --split test --tta ^
    --out "<folder>\\opencities_test.gpkg"
"""
import argparse
import math
import os
import sys
import time

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import geometry_mask, shapes
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape
from shapely.ops import unary_union

from unet_common import TARGET_GSD, load_checkpoint, normalize, open_resampled, read_rgb


class EnsembleModel(torch.nn.Module):
    """Rata-rata probabilitas semua model (model Open Cities ber-aktivasi sigmoid)."""

    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x):
        out = None
        for m in self.models:
            y = torch.sigmoid(m(x).float())
            out = y if out is None else out + y
        return out / len(self.models)


def d4_tta(model, x):
    """ttach.aliases.d4_transform + merge_mode='mean': HorizontalFlip x Rotate90(0/90/180/270)."""
    out = 0
    for flip in (False, True):
        xf = torch.flip(x, dims=[3]) if flip else x
        for k in range(4):
            y = model(torch.rot90(xf, k, dims=[2, 3]))
            y = torch.rot90(y, -k, dims=[2, 3])
            out = out + (torch.flip(y, dims=[3]) if flip else y)
    return out / 8


def main():
    ap = argparse.ArgumentParser(description="Prediksi U-Net bangunan -> GPKG")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--model", action="append", required=True,
                    help="PATH atau ENCODER=PATH; ulangi untuk ensemble")
    ap.add_argument("--out", required=True, help="output .gpkg (raster probabilitas ikut disimpan .tif)")
    ap.add_argument("--area", default=None, help="SHP/GPKG area (opsional), mis. area_split.gpkg")
    ap.add_argument("--split", default=None, help="hanya area dengan split ini, mis. test")
    ap.add_argument("--split-field", default="split")
    ap.add_argument("--tta", action="store_true", help="TTA d4 (8x lebih lama, sama dengan Open Cities)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-area", type=float, default=2.0, help="poligon < N m2 dibuang")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sample", type=int, default=1024)
    ap.add_argument("--cut-edge", type=int, default=256)
    ap.add_argument("--fp32", action="store_true", help="matikan half precision")
    ap.add_argument("--vector-chunk", type=int, default=4096, help=argparse.SUPPRESS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    half = (not a.fp32) and dev.type == "cuda"
    models, names = [], []
    for spec in a.model:
        enc, path = (spec.split("=", 1) if "=" in spec and not os.path.exists(spec) else (None, spec))
        m, enc = load_checkpoint(path, encoder=enc, device=dev)
        models.append(m)
        names.append(f"{enc} ({path})")
    model = EnsembleModel(models).to(dev).eval()
    print("[model] " + "\n        ".join(names))

    src = rasterio.open(a.ortho)
    ras, rinfo = open_resampled(src)
    print(f"[ortho] GSD asli {rinfo['gsd_asli'][0]:.3f} m -> {TARGET_GSD} m "
          f"({rinfo['resampling'] or 'tanpa resample'}), {ras.width}x{ras.height} px")

    # --- wilayah prediksi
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
    print(f"[wilayah] {W}x{H} px ({W * TARGET_GSD:.0f} x {H * TARGET_GSD:.0f} m)"
          + (f", area {a.split or 'semua'} {region.area / 1e4:.2f} ha" if region is not None else ""))

    # --- prediksi per jendela (Predictor Open Cities)
    S, ce = a.sample, a.cut_edge
    step = S - 2 * ce
    blocks = [(x, y) for x in range(-ce, W + ce, step) for y in range(-ce, H + ce, step)]
    prob_path = os.path.splitext(a.out)[0] + "_prob.tif"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=src.crs,
                transform=out_tf, compress="lzw", tiled=True, blockxsize=256, blockysize=256,
                BIGTIFF="IF_NEEDED", nodata=0)
    t0 = time.time()
    n_batches = math.ceil(len(blocks) / a.batch)
    with rasterio.open(prob_path, "w", **prof) as dst, torch.no_grad():
        for bi in range(n_batches):
            bb = blocks[bi * a.batch:(bi + 1) * a.batch]
            data, keep_b = [], []
            for x, y in bb:
                rgb, _ = read_rgb(ras, Window(ox + x, oy + y, S, S))
                if not np.all(rgb == 0):
                    data.append(np.moveaxis(rgb, -1, 0))
                    keep_b.append((x, y))
            if not data:
                continue
            xt = normalize(torch.from_numpy(np.stack(data)).float().to(dev))
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=half):
                pr = d4_tta(model, xt) if a.tta else model(xt)
            pr = pr.float().cpu().numpy()[:, 0]
            for (x, y), p in zip(keep_b, pr):
                wx, wy = x + ce, y + ce
                wh, ww = min(step, H - wy), min(step, W - wx)
                if wh <= 0 or ww <= 0:
                    continue
                # probabilitas disimpan 1..255 (0 = nodata); 128 ~ 0,5
                q = np.clip(np.round(p[ce:ce + wh, ce:ce + ww] * 254) + 1, 1, 255).astype(np.uint8)
                dst.write(q[None], window=Window(wx, wy, ww, wh))
            if (bi + 1) % 20 == 0 or bi + 1 == n_batches:
                el = time.time() - t0
                print(f"  {bi + 1}/{n_batches} batch, {el:.0f}s, sisa ±{el / (bi + 1) * (n_batches - bi - 1):.0f}s",
                      flush=True)

    # --- raster -> poligon (per potongan 4096 px, lalu gabung yang terpotong batas potongan)
    thr_q = int(np.floor(a.threshold * 254 + 1))  # q > thr_q  <=>  p > threshold (kurang lebih)
    polys_in, polys_edge = [], []
    CH = a.vector_chunk
    with rasterio.open(prob_path) as f:
        for cy in range(0, H, CH):
            for cx in range(0, W, CH):
                w = Window(cx, cy, min(CH, W - cx), min(CH, H - cy))
                q = f.read(1, window=w)
                m = (q > thr_q).astype(np.uint8)
                tf = f.window_transform(w)
                if region is not None:
                    m &= (~geometry_mask([region], out_shape=m.shape, transform=tf, invert=False)).astype(np.uint8)
                if not m.any():
                    continue
                touch = (cy > 0 and m[0].any()) or (cx > 0 and m[:, 0].any()) or \
                        (cy + CH < H and m[-1].any()) or (cx + CH < W and m[:, -1].any())
                for geom, v in shapes(m, mask=m.astype(bool), transform=tf):
                    g = shape(geom)
                    b = g.bounds
                    on_edge = touch and (
                        (cx > 0 and b[0] <= tf.c + 1e-6) or (cy > 0 and b[3] >= tf.f - 1e-6) or
                        (cx + CH < W and b[2] >= tf.c + w.width * tf.a - 1e-6) or
                        (cy + CH < H and b[1] <= tf.f + w.height * tf.e + 1e-6))
                    (polys_edge if on_edge else polys_in).append(g)
    if polys_edge:
        merged = unary_union(polys_edge)
        polys_in += list(getattr(merged, "geoms", [merged]))
    gdf = gpd.GeoDataFrame(geometry=polys_in, crs=src.crs)
    gdf = gdf[gdf.geometry.area >= a.min_area].reset_index(drop=True)
    gdf["id"] = np.arange(1, len(gdf) + 1)
    gdf["area_m2"] = gdf.geometry.area.round(2)
    gdf["model"] = " + ".join(n.split(" (")[0] for n in names) + (" +TTA" if a.tta else "")
    gdf.to_file(a.out, driver="GPKG", layer="bangunan_unet")
    print(f"\n[hasil] {len(gdf)} poligon -> {a.out}")
    print(f"[hasil] raster probabilitas -> {prob_path} (nilai 1-255, 128 = 0,5)")
    print(f"Selesai dalam {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
