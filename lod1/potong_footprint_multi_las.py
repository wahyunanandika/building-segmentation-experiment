"""
potong_footprint_multi_las.py

Memilih footprint bangunan (UTUH, tidak dipotong geometrinya) yang tercakup
gabungan beberapa point cloud, sebagai input 3dfier.

Alur:
  1. Baca boundary tiap LAS (output `pdal info --boundary`, JSON).
  2. Gabungkan (union) semua boundary, lalu kecilkan ke dalam sejauh --buffer
     meter (default 3 m = building_radius_vertex_elevation di config 3dfier).
  3. Hitung per bangunan: fraksi_cakupan = luas(footprint ∩ cakupan) / luas(footprint).
  4. fraksi_cakupan >= --ambang  -> footprint_dalam_las.gpkg (input 3dfier)
     sisanya                     -> footprint_luar_las.gpkg  (cek di QGIS)
  5. Simpan juga cakupan_gabungan.gpkg (batas setelah buffer) untuk dicek di QGIS.

File footprint asli tidak diubah. Gabungan "dalam" + "luar" = file asli.

Contoh (Python global, bukan Python console QGIS):
  python potong_footprint_multi_las.py ^
    --footprint "<folder>\\unet_margahayuA_siku.gpkg" ^
    --boundary "<folder>\\b_1-3A.json" "<folder>\\b_3B.json" "<folder>\\b_4.json" "<folder>\\b_5-7.json" ^
    --out-dir "<folder>"

Butuh: shapely >= 2.0, pyogrio, numpy.
"""
import argparse
import json
import os
import sys

import numpy as np
import shapely
from pyogrio import raw


def baca_boundary(path):
    with open(path, "r", encoding="utf-8-sig") as fh:
        teks = fh.read()
    # pdal kadang menulis baris peringatan sebelum JSON; ambil mulai '{' pertama
    i = teks.find("{")
    if i < 0:
        sys.exit(f"ERROR: {path} bukan JSON output pdal info --boundary")
    js = json.loads(teks[i:])
    try:
        wkt = js["boundary"]["boundary"]
    except (KeyError, TypeError):
        sys.exit(f"ERROR: kunci ['boundary']['boundary'] tidak ada di {path}. "
                 "Pastikan dibuat dengan: pdal info --boundary <file.las>")
    g = shapely.from_wkt(wkt)
    if not g.is_valid:
        g = shapely.make_valid(g)
    srs = js["boundary"].get("spatial_reference", "") if isinstance(js["boundary"], dict) else ""
    return g, srs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footprint", required=True, help="GPKG footprint full (mis. unet_margahayuA_siku.gpkg)")
    ap.add_argument("--boundary", required=True, nargs="+", help="JSON hasil pdal info --boundary, satu per LAS")
    ap.add_argument("--out-dir", required=True, help="Folder output")
    ap.add_argument("--buffer", type=float, default=3.0,
                    help="Kecilkan cakupan ke dalam (m). Default 3.0 = building_radius_vertex_elevation")
    ap.add_argument("--ambang", type=float, default=1.0,
                    help="Fraksi luas footprint minimal di dalam cakupan agar dipakai (0-1). Default 1.0 = harus utuh di dalam")
    ap.add_argument("--layer", default=None, help="Nama layer di GPKG footprint (default: layer pertama)")
    a = ap.parse_args()

    if not (0.0 < a.ambang <= 1.0):
        sys.exit("ERROR: --ambang harus di antara 0 dan 1")
    os.makedirs(a.out_dir, exist_ok=True)

    # 1-2. boundary gabungan
    gs = []
    for p in a.boundary:
        g, srs = baca_boundary(p)
        print(f"boundary {os.path.basename(p)}: luas {g.area/1e6:.3f} km2")
        gs.append(g)
    gabung = shapely.union_all(gs)
    cakupan = shapely.buffer(gabung, -a.buffer) if a.buffer > 0 else gabung
    if cakupan.is_empty:
        sys.exit("ERROR: cakupan kosong setelah buffer")
    print(f"cakupan gabungan: {gabung.area/1e6:.3f} km2 -> setelah buffer -{a.buffer} m: {cakupan.area/1e6:.3f} km2")

    # 3. footprint
    m, fids, w, d = raw.read(a.footprint, layer=a.layer, return_fids=True)
    g = shapely.from_wkb(w)
    n = len(g)
    print(f"footprint: {n} bangunan, CRS {m['crs']}")

    xmin, ymin, xmax, ymax = shapely.total_bounds(g)
    bx = cakupan.bounds
    if xmax < bx[0] or xmin > bx[2] or ymax < bx[1] or ymin > bx[3]:
        sys.exit("ERROR: footprint dan boundary tidak bertampalan sama sekali. Cek CRS keduanya.")

    shapely.prepare(cakupan)
    fraksi = np.zeros(n, dtype=float)
    within = shapely.within(g, cakupan)
    fraksi[within] = 1.0
    sebagian = ~within & shapely.intersects(cakupan, g)
    if sebagian.any():
        luas = shapely.area(g[sebagian])
        iris = shapely.area(shapely.intersection(g[sebagian], cakupan))
        with np.errstate(divide="ignore", invalid="ignore"):
            fr = np.where(luas > 0, iris / luas, 0.0)
        fraksi[sebagian] = np.clip(fr, 0.0, 1.0)

    if a.ambang >= 1.0:
        pakai = within
    else:
        pakai = fraksi >= a.ambang

    # 4. tulis (tambah kolom fraksi_cakupan)
    fields = list(m["fields"]) + ["fraksi_cakupan"]
    gtype = m.get("geometry_type") or "Polygon"
    w = np.asarray(w, dtype=object)

    def tulis(path, sel):
        if os.path.exists(path):
            os.remove(path)
        if sel.sum() == 0:
            print(f"(kosong, tidak ditulis) {path}")
            return
        raw.write(path, w[sel], [c[sel] for c in d] + [np.round(fraksi[sel], 4)], fields,
                  crs=m["crs"], geometry_type=gtype, driver="GPKG")
        print(f"ditulis: {path} ({sel.sum()} bangunan)")

    out_dalam = os.path.join(a.out_dir, "footprint_dalam_las.gpkg")
    out_luar = os.path.join(a.out_dir, "footprint_luar_las.gpkg")
    out_cak = os.path.join(a.out_dir, "cakupan_gabungan.gpkg")
    tulis(out_dalam, pakai)
    tulis(out_luar, ~pakai)

    if os.path.exists(out_cak):
        os.remove(out_cak)
    raw.write(out_cak, np.array([shapely.to_wkb(cakupan)], dtype=object),
              [np.array([a.buffer])], ["buffer_m"],
              crs=m["crs"], geometry_type="MultiPolygon", promote_to_multi=True, driver="GPKG")
    print(f"ditulis: {out_cak}")

    # ringkasan
    print("-" * 60)
    print(f"dipakai (fraksi >= {a.ambang}): {pakai.sum()}")
    print(f"dibuang                     : {(~pakai).sum()}")
    print(f"  di luar total (fraksi 0)  : {(fraksi == 0).sum()}")
    print(f"  sebagian (0 < fraksi < 1) : {((fraksi > 0) & (fraksi < 1)).sum()}")
    for t in (0.99, 0.95, 0.9, 0.75, 0.5):
        print(f"  kalau --ambang {t:<4}: dipakai {(fraksi >= t).sum()}")


if __name__ == "__main__":
    main()
