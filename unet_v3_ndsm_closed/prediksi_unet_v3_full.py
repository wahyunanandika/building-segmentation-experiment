#!/usr/bin/env python3
"""
prediksi_unet_v3_full.py  —  SATU perintah: ortho + nDSM -> prob (model v3 / ensemble + TTA) -> poligon v2_3.
Turunan prediksi_unet_v2_3_full.py. Jendela 1024 / cut-edge 256, jendela kosong dilewati, ensemble
rata-rata sigmoid, TTA d4, file prob 3 band (1-255), dan pasca-proses prediksi_unet_v2_3.py SAMA.

Yang berubah:
  - Model: checkpoint train_unet_bangunan_v3.py (in_channels 4: RGB + nDSM). Normalisasi nDSM diambil
    dari checkpoint (ndsm_norm), jadi sama persis dengan saat training. Semua model ensemble harus
    memakai normalisasi yang sama.
  - --ndsm: raster nDSM (meter). Dibaca dengan fungsi yang SAMA dengan buat_dataset_unet_v3.py
    (open_ndsm / read_ndsm): kalau grid sama dengan ortho dibaca langsung, kalau beda di-resample
    bilinear ke grid ortho 0,1 m; nodata -> 0.
  - --ndsm-nol: UJI SAJA. nDSM diganti 0 di semua piksel (seolah tidak ada nDSM). Model v3 tidak pernah
    dilatih tanpa nDSM, jadi ini untuk melihat seberapa jauh hasilnya turun, bukan untuk dipakai.
  - --split: kalau --area berisi kolom split (mis. area_split.gpkg), hanya area split ini yang diproses.
    Poligonnya disimpan sebagai <out>_area.gpkg, bisa dipakai sebagai --area di prediksi_unet_v2_3_full.py
    supaya perbandingan v2 vs v3 memakai area yang sama persis.

Butuh di folder yang sama: prediksi_unet.py, prediksi_unet_v2.py, prediksi_unet_v2_3.py,
train_unet_bangunan_v2.py, train_unet_bangunan_v2_1.py, train_unet_bangunan_v3.py,
buat_dataset_unet.py, buat_dataset_unet_v2.py, buat_dataset_unet_v3.py, unet_common.py, transforms_bangunan.py.

Contoh (area test Jatinangor):
  python prediksi_unet_v3_full.py --ortho "<folder>\\jatinangor_clip.tif" --ndsm "<folder>\\ndsm_10cm.tif" ^
    --model "<folder>\\last.pth" --tta ^
    --area "<folder>\\area_split.gpkg" --split test ^
    --out "<folder>\\v3w_effb1_test.gpkg"
"""
import argparse
import faulthandler
import json
import math
import os
import sys
import time

faulthandler.enable()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def file_sig(paths):
    out = []
    for p in paths:
        st = os.stat(p)
        out.append([os.path.abspath(p).lower(), st.st_size, int(st.st_mtime)])
    return out


def load_v3(path, device):
    import torch

    from train_unet_bangunan_v3 import IN_CHANNELS, build_unet3n
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("classes") != 3 or ck.get("in_channels") != IN_CHANNELS:
        raise SystemExit(f"{path} bukan checkpoint v3 (3 kelas, {IN_CHANNELS} channel input). "
                         "Model v2 (RGB saja) pakai prediksi_unet_v2_3_full.py.")
    m = build_unet3n(ck["encoder"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck["encoder"], ck.get("ndsm_norm")


def predict_v3(a, model, ras, nras, src, ox, oy, W, H, out_tf, prob_path, blocks, S, ce, step, dev, half, nd_max):
    import numpy as np
    import rasterio
    import torch
    from rasterio.windows import Window

    from buat_dataset_unet_v3 import read_ndsm
    from prediksi_unet import d4_tta
    from unet_common import normalize, read_rgb

    prof = dict(driver="GTiff", width=W, height=H, count=3, dtype="uint8", crs=src.crs, transform=out_tf,
                compress="lzw", tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_NEEDED", nodata=0)
    t0 = time.time()
    nb = math.ceil(len(blocks) / a.batch)
    n_nd_nan = n_nd_px = 0
    with rasterio.open(prob_path, "w", **prof) as dst, torch.no_grad():
        dst.descriptions = ("body", "border", "contact")
        for bi in range(nb):
            data, nds, keep_b = [], [], []
            for x, y in blocks[bi * a.batch:(bi + 1) * a.batch]:
                win = Window(ox + x, oy + y, S, S)
                rgb, valid = read_rgb(ras, win)
                if np.all(rgb == 0):
                    continue
                if a.ndsm_nol:
                    nd = np.zeros((S, S), np.float32)
                else:
                    nd = read_ndsm(nras, win)
                    bad = valid & ~np.isfinite(nd)
                    n_nd_nan += int(bad.sum())
                    n_nd_px += int(valid.sum())
                    nd = np.where(np.isfinite(nd) & valid, nd, 0.0).astype(np.float32)
                data.append(np.moveaxis(rgb, -1, 0))
                nds.append(np.clip(nd, 0.0, nd_max) / nd_max)
                keep_b.append((x, y))
            if not data:
                continue
            xt = normalize(torch.from_numpy(np.stack(data)).float().to(dev))
            nt = torch.from_numpy(np.stack(nds)[:, None]).float().to(dev)
            xt = torch.cat([xt, nt], 1)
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
    if not a.ndsm_nol:
        print(f"[ndsm] piksel ortho valid tanpa nilai nDSM (diisi 0): {n_nd_nan / max(1, n_nd_px):.2%} "
              "(jendela overlap ikut terhitung lebih dari sekali)")


def main():
    ap = argparse.ArgumentParser(description="ortho + nDSM -> prob (model v3) -> bangunan v2_3 dalam satu perintah",
                                 epilog="Opsi lain (mis. --t-edge, --fill-holes, --min-frac) diteruskan ke "
                                        "prediksi_unet_v2_3.py.")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--ndsm", default=None, help="nDSM (meter); wajib kecuali --ndsm-nol")
    ap.add_argument("--ndsm-nol", action="store_true", help="UJI: nDSM diganti 0 di semua piksel")
    ap.add_argument("--model", action="append", required=True, help="checkpoint v3; ulangi untuk ensemble")
    ap.add_argument("--out", required=True, help="gpkg hasil; prob = <out>_prob.tif")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--area", default=None, help="opsional: poligon area (inferensi + pasca-proses dibatasi)")
    ap.add_argument("--split", default=None, help="opsional: hanya area dengan split ini (mis. test)")
    ap.add_argument("--split-field", default="split")
    ap.add_argument("--epsg", type=int, default=None, help="paksa kode EPSG output (default: dari ortho)")
    ap.add_argument("--force-infer", action="store_true", help="inferensi ulang walau prob sudah ada")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--device", default="cuda")
    a, rest = ap.parse_known_args()
    if not a.ndsm and not a.ndsm_nol:
        sys.exit("--ndsm wajib (atau --ndsm-nol untuk uji tanpa nDSM).")
    if a.split and not a.area:
        sys.exit("--split butuh --area.")

    import rasterio
    from rasterio.crs import CRS

    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    prob_path = os.path.splitext(a.out)[0] + "_prob.tif"

    area_path = a.area
    if a.split:
        import geopandas as gpd
        ar = gpd.read_file(a.area)
        if a.split_field not in ar.columns:
            sys.exit(f"Field '{a.split_field}' tidak ada di {a.area}.")
        ar = ar[ar[a.split_field].astype(str).str.strip().str.lower() == a.split.lower()]
        if ar.empty:
            sys.exit(f"Tidak ada area dengan {a.split_field} = {a.split}.")
        area_path = os.path.splitext(a.out)[0] + "_area.gpkg"
        ar.to_file(area_path, driver="GPKG")
        print(f"[area] split '{a.split}': {len(ar)} poligon -> {area_path}")

    sig = json.dumps({"ortho": file_sig([a.ortho]), "ndsm": None if a.ndsm_nol else file_sig([a.ndsm]),
                      "ndsm_nol": bool(a.ndsm_nol), "models": file_sig(a.model), "tta": bool(a.tta),
                      "area": file_sig([a.area]) if a.area else None, "split": a.split}, sort_keys=True)

    with rasterio.open(a.ortho) as s:
        code = a.epsg or (s.crs.to_epsg(confidence_threshold=70) if s.crs else None)
        print(f"[ortho] {a.ortho}: GSD {abs(s.transform.a):.4f} m, CRS "
              f"{'EPSG:%d' % code if code else (s.crs.to_string() if s.crs else 'tidak ada')}")

    skip = False
    if os.path.exists(prob_path) and not a.force_infer:
        try:
            with rasterio.open(prob_path) as f:
                skip = f.tags().get("v3_sig") == sig and f.count == 3
        except Exception:
            skip = False
        print(f"[prob] {prob_path} sudah ada: " + ("input/model/TTA sama -> inferensi dilewati" if skip
              else "dari setting lain -> inferensi ulang"))

    if not skip:
        import geopandas as gpd
        import torch
        from rasterio.windows import Window, from_bounds
        from shapely.ops import unary_union

        from buat_dataset_unet_v3 import open_ndsm
        from prediksi_unet_v2 import Ensemble3
        from unet_common import TARGET_GSD, open_resampled

        dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
        half = (not a.fp32) and dev.type == "cuda"
        models, encs, norms = [], [], []
        for p in a.model:
            m, e, n = load_v3(p, dev)
            models.append(m)
            encs.append(e)
            norms.append(json.dumps(n, sort_keys=True))
        if len(set(norms)) != 1:
            sys.exit(f"Normalisasi nDSM antar model berbeda: {set(norms)}. Ensemble harus memakai normalisasi sama.")
        norm = json.loads(norms[0]) or {"kind": "clip_div", "max": 40.0}
        if norm.get("kind") != "clip_div":
            sys.exit(f"Normalisasi nDSM '{norm.get('kind')}' tidak dikenal script ini.")
        nd_max = float(norm["max"])
        model = Ensemble3(models).to(dev).eval()
        print(f"[model] {', '.join(encs)}{' + TTA d4' if a.tta else ''} di {dev}; nDSM clip 0-{nd_max:g} m / {nd_max:g}"
              + ("  [UJI: nDSM = 0]" if a.ndsm_nol else ""))

        src = rasterio.open(a.ortho)
        ras, _ = open_resampled(src)
        nras = None
        if not a.ndsm_nol:
            nras, ninfo = open_ndsm(a.ndsm, ras)
            print(f"[ndsm] {os.path.basename(a.ndsm)}: {ninfo['size'][0]}x{ninfo['size'][1]} px, "
                  f"{ninfo['res'][0]:.3f} m, nodata={ninfo['nodata']}; "
                  + ("grid sama dengan ortho, dibaca langsung" if ninfo["grid_sama_ortho"]
                     else "grid BEDA, di-resample bilinear ke grid ortho"))
        if area_path:
            ar = gpd.read_file(area_path).to_crs(src.crs)
            region = unary_union(list(ar.geometry.make_valid()))
            win = from_bounds(*region.bounds, transform=ras.transform).round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, ras.width, ras.height))
        else:
            win = Window(0, 0, ras.width, ras.height)
        W, H = int(win.width), int(win.height)
        ox, oy = int(win.col_off), int(win.row_off)
        out_tf = ras.window_transform(win)
        print(f"[wilayah] {W}x{H} px ({W * TARGET_GSD:.0f} x {H * TARGET_GSD:.0f} m)")
        S, ce = 1024, 256
        step = S - 2 * ce
        blocks = [(x, y) for x in range(-ce, W + ce, step) for y in range(-ce, H + ce, step)]
        print(f"[inferensi] {len(blocks)} jendela, batch {a.batch}", flush=True)
        ti = time.time()
        predict_v3(a, model, ras, nras, src, ox, oy, W, H, out_tf, prob_path, blocks, S, ce, step, dev, half, nd_max)
        with rasterio.open(prob_path, "r+") as f:
            if code:
                f.crs = CRS.from_epsg(code)
            f.update_tags(v3_sig=sig)
        print(f"[inferensi] selesai {time.time() - ti:.0f}s -> {prob_path}", flush=True)
        del model, models
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    elif code:
        with rasterio.open(prob_path) as f:
            ok = f.crs and f.crs.to_epsg(confidence_threshold=70) == code
        if not ok:
            with rasterio.open(prob_path, "r+") as f:
                f.crs = CRS.from_epsg(code)

    # --- pasca-proses v2_3 (tidak diubah)
    import prediksi_unet_v2_3 as v23
    argv = ["prediksi_unet_v2_3.py", "--prob", prob_path, "--out", a.out]
    if area_path:
        argv += ["--area", area_path]
    sys.argv = argv + rest
    print(f"\n[pasca-proses v2_3] {' '.join(sys.argv[1:])}", flush=True)
    v23.main()
    print(f"\nTotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
