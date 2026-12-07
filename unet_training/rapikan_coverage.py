#!/usr/bin/env python3
"""
rapikan_coverage.py  —  rapikan poligon bangunan raw (v2_3) TANPA merusak dinding bersama rumah dempet.

Kenapa perlu: poligon dari raster (0,1 m) belum "coverage" yang valid menurut GEOS/QGIS. Di dinding
bersama, satu rumah sering punya vertex yang tidak dimiliki rumah sebelahnya (di pertigaan dinding), dan
di sambungan potongan pasca-proses tepinya bisa sedikit beda. QGIS "Simplify coverage" lalu menolak jalan.

Langkah:
  1. Perbaiki geometri invalid (make_valid), ambil bagian poligon terbesar.
  2. Bersihkan coverage: tepi bersama dibuat identik, tumpang tindih dibagi, celah < --gap m (default 0,15,
     celah 1 piksel antar rumah dempet) ditutup ke rumah tetangga.
       - shapely >= 2.2 (GEOS >= 3.14): shapely.coverage_clean
       - versi lama: noding (semua tepi dipotong di setiap pertemuan, lalu petak dikembalikan ke bangunannya)
  3. Sederhanakan sebagai satu coverage (Visvalingam-Whyatt, sama dengan QGIS "Simplify coverage"),
     --tol m (default 0,25). Dinding bersama disederhanakan sekali dan dipakai kedua rumah -> tetap rapat.
  4. Cek hasil: coverage valid?, jumlah tumpang tindih, geometri invalid.

Output: <out>.gpkg layer bangunan (atribut asli + area_m2 dihitung ulang). Raw tidak diubah.
--tol 0 = hanya dibersihkan (hasilnya bisa dipakai di QGIS Vector coverage > Simplify coverage).

Contoh:
  python rapikan_coverage.py --in "<folder>\\unet_margahayu_skeleton_raw.gpkg" --out "<folder>\\unet_margahayu_rapi025.gpkg"
"""
import argparse
import sys
import time

import numpy as np


def largest_polygon(g):
    import shapely
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]
    if not parts:
        return None
    return max(parts, key=lambda p: p.area)


def clean_noding(geoms):
    """Fallback untuk shapely < 2.2: node semua batas, polygonize, kembalikan petak ke bangunannya."""
    import shapely
    from shapely.strtree import STRtree
    lines = shapely.union_all(shapely.boundary(geoms))
    faces = np.array(shapely.get_parts(shapely.polygonize([lines])))
    pts = shapely.point_on_surface(faces)
    tree = STRtree(geoms)
    idx_face, idx_geom = tree.query(pts, predicate="within")
    owner = np.full(len(faces), -1)
    owner[idx_face] = idx_geom  # titik di dalam lebih dari satu bangunan (tumpang tindih) -> yang terakhir
    out = []
    for i in range(len(geoms)):
        f = faces[owner == i]
        out.append(largest_polygon(shapely.union_all(f)) if len(f) else geoms[i])
    return np.array(out, dtype=object)


def main():
    ap = argparse.ArgumentParser(description="rapikan poligon bangunan sebagai coverage (dinding bersama tetap rapat)")
    ap.add_argument("--in", dest="inp", required=True, help="gpkg hasil v2_3")
    ap.add_argument("--layer", default="bangunan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.25, help="m; toleransi simplifikasi (0 = hanya dibersihkan)")
    ap.add_argument("--gap", type=float, default=0.15, help="m; celah lebih sempit ditutup ke rumah tetangga")
    ap.add_argument("--min-area", type=float, default=1.0, help="m2; poligon lebih kecil setelah dirapikan dibuang")
    a = ap.parse_args()

    import geopandas as gpd
    import shapely

    t0 = time.time()
    print(f"[shapely] {shapely.__version__}, GEOS {'.'.join(map(str, shapely.geos_version))}")
    if not hasattr(shapely, "coverage_simplify"):
        sys.exit("Butuh shapely >= 2.1. Jalankan: python -m pip install -U shapely")
    d = gpd.read_file(a.inp, layer=a.layer)
    n0 = len(d)
    print(f"[input] {a.inp} | {a.layer}: {n0} bangunan, CRS {d.crs.to_string() if d.crs else '-'}")

    g = d.geometry.values
    g = np.array([largest_polygon(shapely.make_valid(x)) if not x.is_valid else x for x in g], dtype=object)
    keep = np.array([x is not None for x in g])
    d, g = d[keep].reset_index(drop=True), g[keep]
    g = shapely.set_precision(g, 0.001)  # 1 mm: samakan koordinat yang beda karena pembulatan floating point

    inv = shapely.coverage_invalid_edges(g)
    n_inv = int(np.sum(~shapely.is_empty(inv)))
    print(f"[cek awal] coverage valid: {bool(shapely.coverage_is_valid(g))}; "
          f"{n_inv} bangunan punya tepi tidak cocok dengan tetangga ({time.time() - t0:.0f}s)", flush=True)

    t = time.time()
    if hasattr(shapely, "coverage_clean"):
        c = shapely.coverage_clean(g, gap_width=a.gap)
        how = f"coverage_clean (celah < {a.gap} m ditutup)"
    else:
        c = clean_noding(g)
        how = "noding (shapely < 2.2; celah tidak ditutup)"
    c = np.array([largest_polygon(x) for x in c], dtype=object)
    ok = np.array([x is not None for x in c])
    print(f"[bersihkan] {how}: coverage valid: {bool(shapely.coverage_is_valid(c[ok]))} ({time.time() - t:.0f}s)",
          flush=True)

    if a.tol > 0:
        t = time.time()
        s = np.array(shapely.coverage_simplify(np.array(list(c[ok]), dtype=object), a.tol), dtype=object)
        c[ok] = [largest_polygon(x) for x in s]
        ok = np.array([x is not None for x in c])
        print(f"[sederhanakan] toleransi {a.tol} m ({time.time() - t:.0f}s)", flush=True)

    area = np.array([x.area if x is not None else 0 for x in c])
    keep = ok & (area >= a.min_area)
    out = d[keep].copy()
    out = out.set_geometry(gpd.GeoSeries(list(c[keep]), index=out.index, crs=d.crs))
    if "area_m2" in out.columns:
        out["area_m2"] = out.geometry.area.round(2)

    gv = out.geometry.values
    tree = shapely.STRtree(gv)
    i1, i2 = tree.query(gv, predicate="overlaps")
    pairs = {(min(x, y), max(x, y)) for x, y in zip(i1, i2) if x != y}
    big = sum(1 for x, y in pairs if gv[x].intersection(gv[y]).area > 0.01)
    v0 = sum(len(shapely.get_coordinates(x)) for x in d.geometry.values)
    v1 = sum(len(shapely.get_coordinates(x)) for x in gv)
    print(f"[cek akhir] {len(out)} bangunan (dibuang {n0 - len(out)}), coverage valid: "
          f"{bool(shapely.coverage_is_valid(gv))}, tumpang tindih > 0,01 m2: {big}, "
          f"geometri invalid: {int(np.sum(~shapely.is_valid(gv)))}, vertex {v0} -> {v1}")
    out.to_file(a.out, driver="GPKG", layer=a.layer)
    print(f"[hasil] {a.out} | {a.layer}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
