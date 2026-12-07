#!/usr/bin/env python3
"""
prediksi_unet_v2_3_full.py  —  SATU perintah: ortho -> prob (ensemble + TTA) -> poligon bangunan v2_3.

  1. Inferensi (sama persis dengan prediksi_unet_v2 / v2_1): resample 0,1 m, jendela 1024 / cut-edge 256,
     ensemble rata-rata sigmoid, TTA d4 (--tta). Hasil: <out>_prob.tif.
     Kalau <out>_prob.tif sudah ada dan dibuat dari ortho + model + TTA yang sama, inferensi DILEWATI
     (dicek dari tag di file prob). Paksa ulang dengan --force-infer.
  2. Pasca-proses v2_3 (prediksi_unet_v2_3.py): watershed di peta garis, batas lemah digabung,
     region >= --min-frac body = 1 bangunan. Hasil: <out>.gpkg (layer bangunan, raw) + <out>_batas.tif.
     Semua opsi v2_3 (--t-edge, --fill-holes, --min-frac, --h-core, --min-area, ...) bisa ditulis
     langsung di perintah ini dan diteruskan ke v2_3.
  3. CRS: kalau CRS ortho bisa dikenali sebagai kode EPSG (mis. 23834), prob dan gpkg ditulis dengan
     kode EPSG itu, supaya QGIS tidak menampilkan "Unknown CRS". Paksa dengan --epsg 23834.

Butuh di folder yang sama: prediksi_unet_v2.py, prediksi_unet.py, train_unet_bangunan_v2.py,
unet_common.py, transforms_bangunan.py, prediksi_unet_v2_3.py.

Contoh:
  python prediksi_unet_v2_3_full.py --ortho "<folder>\\cingcin.tif" ^
    --model "<folder>\\last.pth" --model "<folder>\\last.pth" --tta ^
    --out "<folder>\\cingcin_v23.gpkg"
  (tambah mis. --t-edge 0.3 --fill-holes 200 untuk mengatur pasca-proses)
"""
import argparse
import faulthandler
import json
import os
import sys
import time

faulthandler.enable()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def ortho_sig(path, models, tta):
    st = os.stat(path)
    return json.dumps({"ortho": os.path.abspath(path).lower(), "size": st.st_size, "mtime": int(st.st_mtime),
                       "models": [os.path.abspath(m).lower() for m in models],
                       "models_mtime": [int(os.stat(m).st_mtime) for m in models], "tta": bool(tta)},
                      sort_keys=True)


def main():
    ap = argparse.ArgumentParser(description="ortho -> prob -> bangunan v2_3 dalam satu perintah",
                                 epilog="Opsi lain (mis. --t-edge, --fill-holes, --min-frac) diteruskan ke "
                                        "prediksi_unet_v2_3.py.")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--model", action="append", required=True, help="checkpoint v2; ulangi untuk ensemble")
    ap.add_argument("--out", required=True, help="gpkg hasil; prob = <out>_prob.tif")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--area", default=None, help="opsional: poligon area (inferensi + pasca-proses dibatasi)")
    ap.add_argument("--epsg", type=int, default=None, help="paksa kode EPSG output (default: dari ortho)")
    ap.add_argument("--force-infer", action="store_true", help="inferensi ulang walau prob sudah ada")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--device", default="cuda")
    a, rest = ap.parse_known_args()

    import rasterio
    from rasterio.crs import CRS

    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    prob_path = os.path.splitext(a.out)[0] + "_prob.tif"
    sig = ortho_sig(a.ortho, a.model, a.tta)

    with rasterio.open(a.ortho) as s:
        code = a.epsg or (s.crs.to_epsg(confidence_threshold=70) if s.crs else None)
        print(f"[ortho] {a.ortho}: GSD {abs(s.transform.a):.4f} m, CRS "
              f"{'EPSG:%d' % code if code else (s.crs.to_string() if s.crs else 'tidak ada')}")

    skip = False
    if os.path.exists(prob_path) and not a.force_infer:
        try:
            with rasterio.open(prob_path) as f:
                skip = f.tags().get("v23_sig") == sig and f.count == 3
        except Exception:
            skip = False
        print(f"[prob] {prob_path} sudah ada: " + ("ortho/model/TTA sama -> inferensi dilewati" if skip
              else "dari setting lain -> inferensi ulang"))

    if not skip:
        import geopandas as gpd
        import torch
        from rasterio.windows import Window, from_bounds
        from shapely.ops import unary_union

        import prediksi_unet_v2 as v2
        from unet_common import TARGET_GSD, open_resampled

        dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
        half = (not a.fp32) and dev.type == "cuda"
        models, encs = [], []
        for p in a.model:
            m, e = v2.load_v2(p, dev)
            models.append(m)
            encs.append(e)
        model = v2.Ensemble3(models).to(dev).eval()
        print(f"[model] {', '.join(encs)}{' + TTA d4' if a.tta else ''} di {dev}")

        src = rasterio.open(a.ortho)
        ras, _ = open_resampled(src)
        if a.area:
            ar = gpd.read_file(a.area).to_crs(src.crs)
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
        a.sample, a.cut_edge = S, ce
        print(f"[inferensi] {len(blocks)} jendela, batch {a.batch}", flush=True)
        ti = time.time()
        v2._predict(a, model, ras, src, ox, oy, W, H, out_tf, prob_path, blocks, S, ce, step, dev, half)
        with rasterio.open(prob_path, "r+") as f:
            if code:
                f.crs = CRS.from_epsg(code)
            f.update_tags(v23_sig=sig)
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

    # --- pasca-proses v2_3
    import prediksi_unet_v2_3 as v23
    argv = ["prediksi_unet_v2_3.py", "--prob", prob_path, "--out", a.out]
    if a.area:
        argv += ["--area", a.area]
    sys.argv = argv + rest
    print(f"\n[pasca-proses v2_3] {' '.join(sys.argv[1:])}", flush=True)
    v23.main()
    print(f"\nTotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
