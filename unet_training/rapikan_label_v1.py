#!/usr/bin/env python3
"""
rapikan_label_v1.py  —  bersihkan label bangunan hasil digitasi ulang SEBELUM buat_dataset_unet_v2.py.

Turunan rapikan_coverage.py (make_valid -> set_precision 1 mm -> shapely.coverage_clean), dengan beda:
  - TIDAK ada simplifikasi (label digitasi tangan, bentuk tidak diubah).
  - Celah antar bangunan TIDAK ditutup (gap_width = 0), karena ada celah asli. Celah sempit hanya dilaporkan.
  - Overlap dibagi dengan aturan 'longest_border' (default coverage_clean = aturan GRASS v.clean rmarea):
    area overlap diberikan ke bangunan yang berbagi batas terpanjang dengan area itu.
  - Overlap BESAR (>= --overlap-flag x luas bangunan yang lebih kecil, default 10%) tidak disentuh:
    kedua bangunan dikeluarkan dari pembersihan dan dilaporkan (kemungkinan dobel / salah digitasi).
  - Laporan otomatis di gpkg output + file teks.

Ambang (Jatinangor GSD 10 cm, dataset dibaca 0,1 m/px):
  --noise 0.10      m; overlap selebar <= ini = noise digitasi (<= 1 piksel training). Overlap lebih lebar
                    (tapi < 10%) tetap dibenerin, hanya ditandai 'sedang' di laporan supaya bisa dicek.
  --gap-report 0.10 m; celah antar bangunan yang lebih sempit dari ini dilaporkan sebagai calon sliver.
                    Celah 10-50 cm dianggap celah asli (rentang channel contact 5 px).

Output <out>.gpkg:
  bangunan          label bersih: atribut asli + qc_id (nomor baris input) + qc_flag
  lap_invalid       geometri invalid / multipart yang diperbaiki (luas sebelum, sesudah, hilang)
  lap_overlap       setiap pasangan overlap: luas, rasio, lebar perkiraan, kategori kecil/sedang/besar
  lap_gap           celah < --gap-report m yang menyentuh >= 2 bangunan (cek: sliver atau celah asli)
  lap_berubah_besar bangunan yang luasnya berubah > --change-flag (default 20%) setelah dibersihkan
<out>_laporan.txt   ringkasan angka

Input tidak diubah. Jalankan per file label (semua wilayah sekaligus, jangan dipotong per area).

Contoh (Command Prompt, Python global):
  set PROJ_LIB=
  set PROJ_DATA=
  python rapikan_label_v1.py --in "<folder>\\label_digit_ulang.gpkg" --layer bangunan ^
    --out "<folder>\\label_digit_ulang_bersih.gpkg"

Lalu dataset (pipeline v2w):
  python buat_dataset_unet_v2.py --ortho "...\\jatinangor_clip.tif" --building "...\\label_digit_ulang_bersih.gpkg" ^
    --area "...\\area_digit_ulang.gpkg" --border-px 3 --contact-px 5 --out "..."

Dependensi: shapely >= 2.2 (GEOS >= 3.14), geopandas, pyogrio
"""
import argparse
import os
import sys
import time

import numpy as np

OUT_LAYERS = ("bangunan", "lap_invalid", "lap_overlap", "lap_gap", "lap_berubah_besar")


def largest_polygon(g):
    """Ambil bagian Polygon terbesar (sama dengan rapikan_coverage.py)."""
    import shapely
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]
    if not parts:
        return None
    return max(parts, key=lambda p: p.area)


def read_input(path, layer):
    import geopandas as gpd
    import pyogrio
    layers = [str(x[0]) for x in pyogrio.list_layers(path)]
    if layer is None:
        if len(layers) > 1:
            sys.exit(f"{path} punya {len(layers)} layer {layers}. Pilih dengan --layer.")
        layer = layers[0]
    elif layer not in layers:
        sys.exit(f"Layer '{layer}' tidak ada di {path}. Layer yang ada: {layers}")
    d = gpd.read_file(path, layer=layer, engine="pyogrio")
    return d, layer


def main():
    ap = argparse.ArgumentParser(description="bersihkan label bangunan (overlap, self-intersection) + laporan")
    ap.add_argument("--in", dest="inp", required=True, help="gpkg/shp label bangunan")
    ap.add_argument("--layer", default=None, help="nama layer (wajib kalau gpkg punya > 1 layer)")
    ap.add_argument("--out", required=True, help="gpkg output BARU")
    ap.add_argument("--noise", type=float, default=0.10, help="m; batas lebar overlap 'kecil' (default 0,10)")
    ap.add_argument("--overlap-flag", type=float, default=0.10,
                    help="rasio overlap / luas bangunan lebih kecil; >= ini tidak disentuh (default 0,10)")
    ap.add_argument("--gap-report", type=float, default=0.10, help="m; celah lebih sempit dilaporkan (default 0,10)")
    ap.add_argument("--change-flag", type=float, default=0.20,
                    help="perubahan luas relatif yang dilaporkan di lap_berubah_besar (default 0,20)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import geopandas as gpd
    import pandas as pd
    import shapely

    t0 = time.time()
    print(f"[shapely] {shapely.__version__}, GEOS {'.'.join(map(str, shapely.geos_version))}")
    if not hasattr(shapely, "coverage_clean"):
        sys.exit("Butuh shapely >= 2.2 (GEOS >= 3.14). Jalankan: python -m pip install -U shapely")
    if os.path.abspath(a.out) == os.path.abspath(a.inp):
        sys.exit("--out tidak boleh sama dengan --in.")
    if os.path.exists(a.out):
        if not a.overwrite:
            sys.exit(f"{a.out} sudah ada. Pakai --overwrite atau nama lain.")
        os.remove(a.out)

    d, layer = read_input(a.inp, a.layer)
    if d.crs is None:
        sys.exit("Label tidak punya CRS.")
    if not d.crs.is_projected:
        sys.exit(f"CRS {d.crs.to_string()} bukan proyeksi (meter). Reproject dulu ke UTM/TM-3.")
    d = d.reset_index(drop=True)
    d["qc_id"] = np.arange(len(d))
    n0 = len(d)
    print(f"[input] {a.inp} | {layer}: {n0} fitur, CRS {d.crs.to_string()}")

    # ------------------------------------------------------------------ 1. geometri invalid / multipart
    g_in = d.geometry.values
    empty = np.array([x is None or x.is_empty for x in g_in])
    g = np.empty(n0, dtype=object)
    inv_rows = []
    for i, x in enumerate(g_in):
        if empty[i]:
            g[i] = None
            continue
        if x.geom_type not in ("Polygon", "MultiPolygon"):
            g[i] = None
            inv_rows.append(dict(qc_id=i, masalah=f"tipe {x.geom_type}", luas_awal=0.0, luas_akhir=0.0,
                                 luas_hilang=0.0, geometry=x.centroid))
            continue
        valid = x.is_valid
        multi = x.geom_type == "MultiPolygon" and len(x.geoms) > 1
        if valid and not multi:
            g[i] = x if x.geom_type == "Polygon" else x.geoms[0]
            continue
        fixed = shapely.make_valid(x) if not valid else x
        y = largest_polygon(fixed)
        a0 = shapely.area(fixed) if fixed is not None else 0.0
        a1 = y.area if y is not None else 0.0
        why = []
        if not valid:
            why.append("invalid: " + shapely.is_valid_reason(x).split("[")[0].strip())
        if multi or (fixed is not None and len(shapely.get_parts(fixed)) > 1):
            why.append("multipart, ambil bagian terbesar")
        inv_rows.append(dict(qc_id=i, masalah="; ".join(why), luas_awal=round(float(a0), 3),
                             luas_akhir=round(float(a1), 3), luas_hilang=round(float(a0 - a1), 3),
                             geometry=x))
        g[i] = y
    n_empty = int(empty.sum())
    keep = np.array([x is not None for x in g])
    print(f"[1 validasi] {len(inv_rows)} fitur diperbaiki/dicatat, {n_empty} kosong, "
          f"{int((~keep).sum()) - n_empty} dibuang karena bukan poligon")

    d = d[keep].reset_index(drop=True)
    g = shapely.set_precision(np.array(list(g[keep]), dtype=object), 0.001)  # 1 mm, sama rapikan_coverage.py
    g = np.array([largest_polygon(x) for x in g], dtype=object)
    ok = np.array([x is not None for x in g])
    d, g = d[ok].reset_index(drop=True), g[ok]
    area_before = shapely.area(g)
    n = len(g)

    # ------------------------------------------------------------------ 2. deteksi overlap
    tree = shapely.STRtree(g)
    i1, i2 = tree.query(g, predicate="intersects")
    m = i1 < i2
    i1, i2 = i1[m], i2[m]
    inter = shapely.intersection(g[i1], g[i2])
    ia = shapely.area(inter)
    m = ia > 1e-6
    i1, i2, inter, ia = i1[m], i2[m], inter[m], ia[m]
    small = np.minimum(area_before[i1], area_before[i2])
    ratio = ia / np.maximum(small, 1e-9)
    per = shapely.length(inter)
    width = np.where(per > 0, 2 * ia / per, 0.0)  # lebar perkiraan untuk potongan tipis
    kat = np.where(ratio >= a.overlap_flag, "besar", np.where(width <= a.noise, "kecil", "sedang"))
    big_ids = np.unique(np.concatenate([i1[kat == "besar"], i2[kat == "besar"]])) if len(i1) else np.array([], int)
    print(f"[2 overlap] {len(i1)} pasangan: kecil {int((kat == 'kecil').sum())}, "
          f"sedang {int((kat == 'sedang').sum())}, besar {int((kat == 'besar').sum())} "
          f"({len(big_ids)} bangunan tidak disentuh)")

    # ------------------------------------------------------------------ 3. coverage_clean (tanpa tutup celah)
    t = time.time()
    use = np.ones(n, bool)
    use[big_ids] = False
    c = g.copy()
    if use.any():
        cleaned = shapely.coverage_clean(g[use], gap_width=0.0, merge_strategy="longest_border")
        c[use] = [largest_polygon(x) for x in cleaned]
    lost = np.array([x is None for x in c])
    print(f"[3 coverage_clean] {int(use.sum())} bangunan, longest_border, celah tidak ditutup; "
          f"{int(lost.sum())} habis terserap tetangga ({time.time() - t:.0f}s)", flush=True)

    # ------------------------------------------------------------------ 4. perubahan luas
    area_after = np.array([x.area if x is not None else 0.0 for x in c])
    rel = np.abs(area_after - area_before) / np.maximum(area_before, 1e-9)
    chg = np.where((rel > a.change_flag) | lost)[0]

    # ------------------------------------------------------------------ 5. celah sempit (setelah bersih)
    t = time.time()
    keep2 = ~lost
    cg = np.array(list(c[keep2]), dtype=object)
    r = a.gap_report / 2.0
    gaps = []
    if len(cg):
        u = shapely.union_all(cg)
        closed = shapely.buffer(shapely.buffer(u, r, join_style="mitre", mitre_limit=5.0),
                                -r, join_style="mitre", mitre_limit=5.0)
        pieces = shapely.get_parts(shapely.difference(closed, u))
        pieces = pieces[shapely.area(pieces) > 1e-4]
        if len(pieces):
            t2 = shapely.STRtree(cg)
            pi, bi = t2.query(shapely.buffer(pieces, 0.002), predicate="intersects")
            cnt = np.bincount(pi, minlength=len(pieces))
            for k in np.where(cnt >= 2)[0]:
                p = pieces[k]
                pa, pp = p.area, p.length
                gaps.append(dict(luas_m2=round(float(pa), 4), lebar_m=round(float(2 * pa / pp), 3) if pp else 0.0,
                                 n_bangunan=int(cnt[k]), geometry=p))
    print(f"[5 celah] {len(gaps)} celah < {a.gap_report} m antar >= 2 bangunan ({time.time() - t:.0f}s)")

    # ------------------------------------------------------------------ 6. tulis
    qid = d["qc_id"].values
    flags = [[] for _ in range(n)]
    fixed_ids = {row["qc_id"] for row in inv_rows}
    for j in range(n):
        if qid[j] in fixed_ids:
            flags[j].append("diperbaiki")
    for j in big_ids:
        flags[j].append("overlap_besar")
    for j in np.unique(np.concatenate([i1[kat == "sedang"], i2[kat == "sedang"]])) if len(i1) else []:
        flags[j].append("overlap_sedang")
    for j in chg:
        flags[j].append("luas_berubah")

    out = d[keep2].copy()
    out["qc_flag"] = [";".join(flags[j]) for j in np.where(keep2)[0]]
    out = out.set_geometry(gpd.GeoSeries(list(cg), index=out.index, crs=d.crs))
    for col in ("area_m2", "luas", "Shape_Area", "SHAPE_Area"):
        if col in out.columns:
            out[col] = out.geometry.area.round(2)
    out.to_file(a.out, layer="bangunan", driver="GPKG")

    crs = d.crs
    lap_inv = gpd.GeoDataFrame(inv_rows, geometry="geometry", crs=crs) if inv_rows else None
    lap_ov = gpd.GeoDataFrame(dict(qc_id_a=qid[i1], qc_id_b=qid[i2], luas_m2=np.round(ia, 4),
                                   rasio=np.round(ratio, 4), lebar_m=np.round(width, 3), kategori=kat,
                                   ditangani=np.where(kat == "besar", "tidak (cek manual)", "coverage_clean")),
                              geometry=list(inter), crs=crs) if len(i1) else None
    lap_gap = gpd.GeoDataFrame(gaps, geometry="geometry", crs=crs) if gaps else None
    lap_chg = gpd.GeoDataFrame(dict(qc_id=qid[chg], luas_awal=np.round(area_before[chg], 3),
                                    luas_akhir=np.round(area_after[chg], 3),
                                    perubahan=np.round(rel[chg], 3)),
                               geometry=list(g[chg]), crs=crs) if len(chg) else None
    for name, lay in (("lap_invalid", lap_inv), ("lap_overlap", lap_ov), ("lap_gap", lap_gap),
                      ("lap_berubah_besar", lap_chg)):
        if lay is not None and len(lay):
            # geometri campuran (titik/poligon/multi) -> tulis sebagai geometri umum
            lay.to_file(a.out, layer=name, driver="GPKG", geometry_type="Unknown")

    # ------------------------------------------------------------------ 7. cek akhir + laporan
    gv = out.geometry.values
    tr = shapely.STRtree(gv)
    j1, j2 = tr.query(gv, predicate="intersects")
    pairs = {(min(x, y), max(x, y)) for x, y in zip(j1, j2) if x != y}
    big_left = sum(1 for x, y in pairs if gv[x].intersection(gv[y]).area > 0.01)
    untouched = out["qc_flag"].str.contains("overlap_besar").values
    lines = [
        f"input            : {a.inp} | {layer}",
        f"output           : {a.out}",
        f"CRS              : {crs.to_string()}",
        f"ambang           : noise {a.noise} m, overlap-flag {a.overlap_flag:.0%}, gap-report {a.gap_report} m",
        f"fitur input      : {n0} (kosong {n_empty})",
        f"diperbaiki       : {len(inv_rows)} (lap_invalid)",
        f"overlap          : {len(i1)} pasangan; kecil {int((kat == 'kecil').sum())}, "
        f"sedang {int((kat == 'sedang').sum())}, besar {int((kat == 'besar').sum())} (lap_overlap)",
        f"tidak disentuh   : {len(big_ids)} bangunan (overlap besar, qc_flag=overlap_besar)",
        f"terserap habis   : {int(lost.sum())}",
        f"luas berubah >{a.change_flag:.0%} : {len(chg)} (lap_berubah_besar)",
        f"celah < {a.gap_report} m   : {len(gaps)} (lap_gap)",
        f"bangunan output  : {len(out)}",
        f"coverage valid   : {bool(shapely.coverage_is_valid(gv))} (semua); "
        f"{bool(shapely.coverage_is_valid(gv[~untouched]))} (tanpa bangunan overlap_besar)",
        f"overlap > 0,01 m2 tersisa: {big_left} pasangan (seharusnya hanya dari overlap besar)",
        f"geometri invalid : {int(np.sum(~shapely.is_valid(gv)))}",
        f"waktu            : {time.time() - t0:.0f} s",
    ]
    print("\n".join("[hasil] " + s for s in lines))
    with open(os.path.splitext(a.out)[0] + "_laporan.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
