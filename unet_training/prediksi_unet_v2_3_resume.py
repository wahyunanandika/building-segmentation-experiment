#!/usr/bin/env python3
"""
prediksi_unet_v2_3_resume.py  —  pasca-proses v2_3 yang SAMA PERSIS, tapi tahan crash dan bisa dilanjutkan.

Hasil (gpkg + _batas.tif) identik dengan prediksi_unet_v2_3.py: fungsi segment, to_polygon, dan
fill_small_holes dipanggil langsung dari prediksi_unet_v2_3.py (tidak disalin), ukuran potongan, margin,
urutan, dan semua parameter sama. Yang berbeda hanya cara menjalankannya:

  1. Setiap potongan dikerjakan di proses Python baru (--per-proses, default 1 potongan per proses).
     Kalau memori proses rusak, kerusakannya tidak terbawa ke potongan berikutnya.
  2. Hasil tiap potongan langsung disimpan ke folder <out>_parts\\. Kalau crash / listrik mati / Ctrl+C,
     jalankan perintah yang SAMA lagi: potongan yang sudah selesai dilewati.
  3. Potongan yang crash otomatis diulang (maks 3x). Kalau tetap gagal, skrip berhenti dan mencetak
     nomor + koordinat potongan itu (tidak ada potongan yang dilewati diam-diam).
  4. Setelah semua potongan selesai: digabung jadi <out>.gpkg (layer bangunan) + <out>_batas.tif,
     lalu folder _parts dihapus.

Butuh prediksi_unet_v2_3.py di folder yang sama. Inferensi TIDAK dijalankan; hanya membaca _prob.tif.

Contoh:
  python prediksi_unet_v2_3_resume.py --prob "<folder>\\xxx_prob.tif" --out "<folder>\\xxx.gpkg"
  (opsi v2_3 lain, mis. --area, --t-edge, --fill-holes, ditulis sama seperti di prediksi_unet_v2_3.py)
"""
import argparse
import faulthandler
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import zlib

import numpy as np

faulthandler.enable()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MAX_COBA = 3


def build_parser():
    # argumen dan default sama dengan prediksi_unet_v2_3.py
    ap = argparse.ArgumentParser(description="pasca-proses v2_3 (hasil identik) yang bisa dilanjutkan setelah crash")
    ap.add_argument("--prob", required=True, help="*_prob.tif 3 band")
    ap.add_argument("--out", required=True)
    ap.add_argument("--area", default=None, help="opsional: batasi ke poligon area")
    ap.add_argument("--t-body", type=float, default=0.5)
    ap.add_argument("--t-line", type=float, default=0.3)
    ap.add_argument("--t-core", type=float, default=0.2)
    ap.add_argument("--h-core", type=float, default=0.2)
    ap.add_argument("--w-dist", type=float, default=0.1)
    ap.add_argument("--t-edge", type=float, default=0.4)
    ap.add_argument("--min-edge-px", type=int, default=1)
    ap.add_argument("--min-frac", type=float, default=0.5)
    ap.add_argument("--min-area", type=float, default=4.0)
    ap.add_argument("--min-width", type=float, default=1.0)
    ap.add_argument("--wall", type=float, default=1.0)
    ap.add_argument("--fill-holes", type=float, default=25.0)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--margin", type=int, default=512)
    ap.add_argument("--per-proses", type=int, default=1,
                    help="jumlah potongan per proses Python (default 1). Lebih besar = lebih cepat, isolasi lebih lemah")
    ap.add_argument("--_kerja", default=None, help=argparse.SUPPRESS)  # internal: daftar potongan untuk proses anak
    return ap


def chunk_list(W, H, size):
    # urutan sama dengan prediksi_unet_v2_3.py
    return [(cx, cy) for cy in range(0, H, size) for cx in range(0, W, size)]


def windows(k, cx, cy, W, H, a):
    from rasterio.windows import Window
    core = Window(cx, cy, min(a.chunk, W - cx), min(a.chunk, H - cy))
    x0, y0 = max(0, cx - a.margin), max(0, cy - a.margin)
    x1, y1 = min(W, cx + a.chunk + a.margin), min(H, cy + a.chunk + a.margin)
    return core, Window(x0, y0, x1 - x0, y1 - y0), x0, y0


def part_path(pdir, k):
    return os.path.join(pdir, f"c{k:05d}.pkl")


def save_part(pdir, k, data):
    tmp = part_path(pdir, k) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, part_path(pdir, k))  # atomik: file part hanya ada kalau lengkap


def load_part(pdir, k):
    with open(part_path(pdir, k), "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------------------------- proses anak
def kerja(a, ks):
    """Kerjakan potongan ks persis seperti loop di prediksi_unet_v2_3.main, simpan per potongan."""
    import prediksi_unet_v2_3 as v23
    import geopandas as gpd
    import rasterio
    import shapely
    from rasterio.features import geometry_mask, shapes
    from shapely.geometry import Point
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union

    src = rasterio.open(a.prob)
    a.gsd = abs(src.transform.a)
    W, H = src.width, src.height
    region = None
    if a.area:
        ar = gpd.read_file(a.area).to_crs(src.crs)
        region = unary_union(list(ar.geometry.make_valid()))
    chunks = chunk_list(W, H, a.chunk)
    for k in ks:
        cx, cy = chunks[k]
        core, w, x0, y0 = windows(k, cx, cy, W, H, a)
        geoms, scores = [], []
        stats = {"gagal": 0}
        batas_c = None
        q = src.read(window=w)
        if (q[0] > 0).any():
            p = np.where(q > 0, (q.astype(np.float32) - 1) / 254, 0).astype(np.float32)
            tf = src.window_transform(w)
            if region is not None:
                p[:, geometry_mask([region], out_shape=p.shape[1:], transform=tf)] = 0
            lab, batas = v23.segment(p[0], p[1], p[2], a, stats)
            ys, xs = cy - y0, cx - x0
            batas_c = np.ascontiguousarray(batas[ys:ys + int(core.height), xs:xs + int(core.width)])
            if lab.any():
                ctf = src.window_transform(core)
                core_box = sbox(ctf.c, ctf.f + core.height * ctf.e, ctf.c + core.width * ctf.a, ctf.f)
                nl = int(lab.max()) + 1
                cnt = np.bincount(lab.ravel(), minlength=nl)
                ssum = np.bincount(lab.ravel(), weights=p[0].ravel(), minlength=nl)
                parts = {}
                for gj, v in shapes(lab, mask=lab > 0, transform=tf):
                    g = v23.to_polygon(gj)
                    if g is None:
                        stats["gagal"] += 1
                        continue
                    parts.setdefault(int(v), []).append(g)
                for v, ps in parts.items():
                    try:
                        g = unary_union(ps)
                        polys = [s for s in getattr(g, "geoms", [g]) if s.geom_type == "Polygon"]
                        g = max(polys, key=lambda s: s.area)
                    except Exception:
                        stats["gagal"] += 1
                        continue
                    g = v23.fill_small_holes(g, a.fill_holes)
                    if g.area < a.min_area:
                        continue
                    c = g.centroid
                    if core_box.contains(Point(c.x, c.y)):
                        geoms.append(g)
                        scores.append(round(float(ssum[v] / max(1, cnt[v])), 3))
        save_part(a._pdir, k, {
            "wkb": [bytes(b) for b in shapely.to_wkb(geoms)] if geoms else [],
            "score": scores,
            "stats": stats,
            "batas": None if batas_c is None else (batas_c.shape, zlib.compress(batas_c.tobytes(), 1)),
        })


# ----------------------------------------------------------------------------------------------- proses utama
def signature(a):
    st = os.stat(a.prob)
    d = {k: v for k, v in vars(a).items() if k not in ("out", "per_proses", "_kerja", "_pdir")}
    d["prob"] = os.path.abspath(a.prob).lower()
    d["prob_size"], d["prob_mtime"] = st.st_size, int(st.st_mtime)
    if a.area:
        d["area"] = os.path.abspath(a.area).lower()
        d["area_mtime"] = int(os.stat(a.area).st_mtime)
    return d


def main():
    ap = build_parser()
    a = ap.parse_args()
    a._pdir = os.path.splitext(os.path.abspath(a.out))[0] + "_parts"

    if a._kerja is not None:  # proses anak
        kerja(a, [int(x) for x in a._kerja.split(",")])
        return

    import prediksi_unet_v2_3 as v23
    v23.check_env()
    import rasterio

    t0 = time.time()
    with rasterio.open(a.prob) as src:
        if src.count != 3:
            sys.exit(f"{a.prob} bukan prob 3 band (body, border, contact).")
        W, H = src.width, src.height
        gsd = abs(src.transform.a)
        crs, transform = src.crs, src.transform
    chunks = chunk_list(W, H, a.chunk)
    n = len(chunks)
    print(f"[prob] {a.prob}: {W}x{H} px, {gsd:.3f} m/px")

    # folder parts: lanjutkan hanya kalau setting-nya sama
    os.makedirs(a._pdir, exist_ok=True)
    meta_path = os.path.join(a._pdir, "setting.json")
    sig = signature(a)
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        if old != sig:
            beda = sorted(k for k in set(old) | set(sig) if old.get(k) != sig.get(k))
            sys.exit(f"[stop] folder {a._pdir} berisi hasil dari setting lain (beda: {', '.join(beda)}).\n"
                     f"       Pakai setting yang sama untuk melanjutkan, atau hapus folder itu untuk mulai dari awal.")
    else:
        with open(meta_path, "w") as f:
            json.dump(sig, f, indent=1)

    done = [os.path.exists(part_path(a._pdir, k)) for k in range(n)]
    total = 0
    for k in range(n):
        if done[k]:
            total += len(load_part(a._pdir, k)["wkb"])
    n_done = sum(done)
    print(f"[proses] {n} potongan {a.chunk} px (margin {a.margin} px), {a.per_proses} potongan per proses")
    if n_done:
        print(f"[lanjut] {n_done} potongan sudah selesai sebelumnya ({total} bangunan), dilewati", flush=True)

    # potongan kosong (tanpa prob) langsung dicatat, tanpa membuat proses baru
    from rasterio.windows import Window  # noqa: F401
    a_tmp = argparse.Namespace(chunk=a.chunk, margin=a.margin)
    todo = []
    with rasterio.open(a.prob) as src:
        for k in range(n):
            if done[k]:
                continue
            cx, cy = chunks[k]
            _, w, _, _ = windows(k, cx, cy, W, H, a_tmp)
            if not (src.read(1, window=w) > 0).any():
                save_part(a._pdir, k, {"wkb": [], "score": [], "stats": {"gagal": 0}, "batas": None})
                done[k] = True
            else:
                todo.append(k)
    n_kosong = sum(done) - n_done
    if n_kosong:
        print(f"[proses] {n_kosong} potongan kosong (tanpa data prob)")
    print(f"[proses] {len(todo)} potongan dikerjakan", flush=True)

    # kerjakan per kelompok di proses anak; crash -> potongan yang belum selesai diulang
    base = [sys.executable, "-X", "faulthandler", os.path.abspath(__file__)] + sys.argv[1:]
    gagal = {}
    t1 = time.time()
    i, n_kerja = 0, 0
    while i < len(todo):
        grp = [k for k in todo[i:i + max(1, a.per_proses)] if not os.path.exists(part_path(a._pdir, k))]
        if not grp:
            i += max(1, a.per_proses)
            continue
        try:
            rc = subprocess.call(base + ["--_kerja", ",".join(map(str, grp))])
        except KeyboardInterrupt:
            sys.exit(f"\n[stop] dihentikan. {sum(os.path.exists(part_path(a._pdir, k)) for k in range(n))}/{n} "
                     f"potongan tersimpan; jalankan perintah yang sama untuk melanjutkan.")
        for k in grp:
            if os.path.exists(part_path(a._pdir, k)) and not done[k]:
                done[k] = True
                n_kerja += 1
                total += len(load_part(a._pdir, k)["wkb"])
                el = time.time() - t1
                sisa = len(todo) - n_kerja
                print(f"  {sum(done)}/{n} potongan, {total} bangunan, {time.time() - t0:.0f}s, "
                      f"sisa ±{el / n_kerja * sisa:.0f}s", flush=True)
        if rc != 0:
            k = next((k for k in grp if not done[k]), None)
            if k is not None:
                gagal[k] = gagal.get(k, 0) + 1
                cx, cy = chunks[k]
                x, y = transform * (cx, cy)
                print(f"[crash] potongan {k + 1} (kode {rc}), percobaan {gagal[k]}/{MAX_COBA}", flush=True)
                if gagal[k] >= MAX_COBA:
                    sys.exit(f"[stop] potongan {k + 1} gagal {MAX_COBA}x berturut-turut. Pojok kiri atas potongan: "
                             f"x={x:.2f}, y={y:.2f} (kolom {cx}, baris {cy}, {a.chunk} px).\n"
                             f"       {sum(done)}/{n} potongan tersimpan di {a._pdir}; jalankan perintah yang sama "
                             f"untuk mencoba lagi.")
            continue  # ulang kelompok yang sama (potongan yang sudah selesai dilewati)
        i += max(1, a.per_proses)

    # gabung -> gpkg + batas, urutan sama dengan prediksi_unet_v2_3.py
    import geopandas as gpd
    import shapely
    print("[gabung] menyusun gpkg dan _batas.tif ...", flush=True)
    bpath = os.path.splitext(a.out)[0] + "_batas.tif"
    bprof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=crs, transform=transform,
                 compress="lzw", tiled=True, blockxsize=256, blockysize=256, nodata=0, BIGTIFF="IF_NEEDED")
    wkb, scores = [], []
    stats = {"gagal": 0}
    with rasterio.open(bpath, "w", **bprof) as bdst:
        for k, (cx, cy) in enumerate(chunks):
            d = load_part(a._pdir, k)
            wkb += d["wkb"]
            scores += d["score"]
            for key, v in d["stats"].items():
                stats[key] = stats.get(key, 0) + v
            if d["batas"] is not None:
                shp, z = d["batas"]
                core, _, _, _ = windows(k, cx, cy, W, H, a)
                bdst.write(np.frombuffer(zlib.decompress(z), np.uint8).reshape(shp)[None], window=core)
    geoms = list(shapely.from_wkb(wkb)) if wkb else []
    d = gpd.GeoDataFrame({"id": np.arange(1, len(geoms) + 1), "score": scores}, geometry=geoms, crs=crs)
    d["area_m2"] = d.geometry.area.round(2)
    if os.path.exists(a.out):
        os.remove(a.out)
    d.to_file(a.out, driver="GPKG", layer="bangunan")
    print(f"\n[region] {stats.get('region', 0)} region awal, {stats.get('gabung', 0)} digabung "
          f"(batas lemah < {a.t_edge}), {stats.get('bangunan', 0)} jadi bangunan")
    if stats["gagal"]:
        print(f"[peringatan] {stats['gagal']} potongan poligon gagal dikonversi")
    if gagal:
        print(f"[info] {len(gagal)} potongan sempat crash lalu berhasil diulang: "
              f"{', '.join(str(k + 1) for k in sorted(gagal))}")
    print(f"[hasil] {len(d)} bangunan (raw) -> {a.out}")
    print(f"[hasil] garis batas antar bangunan -> {bpath}  (nilai = kekuatan garis model x 255)")
    shutil.rmtree(a._pdir, ignore_errors=True)
    print(f"Selesai dalam {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
