#!/usr/bin/env python3
"""
prediksi_unet_v2_3.py  —  prob 3 band (body, border, contact) -> poligon bangunan RAW.
Batas bangunan diambil dari PUNCAK garis model (border + contact), pola OWT-UCM
(Arbelaez dkk., "From Contours to Regions", CVPR 2009; PAMI 2011):

  1. Area bangunan  S = body (> --t-body) atau garis (> --t-line), lubangnya diisi
                       -> bercak di atap tidak membuat lubang.
  2. Peta garis     E = max(P border, P contact)  (punggung bukit = garis putih di prob).
  3. Watershed      di E, di dalam S. Inti = puncak jarak-ke-garis di area tanpa garis (E < --t-core),
                    jadi tiap badan rumah dapat inti sendiri walau garis di antaranya putus.
                    Batas region jatuh tepat di puncak garis dan SELALU tertutup.
  4. Gabung         dua region bertetangga digabung kalau kekuatan batasnya (rata-rata E di sepanjang
                    garis batas) < --t-edge. Garis kuat = batas rumah, garis lemah = bukan.
  5. Bangunan       region dengan >= --min-frac luasnya body = 1 bangunan, diisi penuh.
                    Region tipis (< --min-width) / kecil dan piksel garis batas dibagi ke bangunan
                    tetangga -> rumah dempet berbagi dinding, tanpa celah.

Output (raw, tanpa simplifikasi/regularisasi):
  <out>.gpkg          layer bangunan (id, score = rata-rata P body, area_m2)
  <out>_batas.tif     kekuatan setiap garis batas yang DIPAKAI (0-255 = E x 255) -> cek di QGIS
                      di mana model memotong dan seberapa yakin.

Contoh:
  python prediksi_unet_v2_3.py --prob "<folder>\\xxx_prob.tif" --out "<folder>\\xxx_v23.gpkg"
"""
import argparse
import faulthandler
import os
import sys
import time

import numpy as np

faulthandler.enable()

C4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def check_env():
    import shapely
    v = tuple(int(x) for x in shapely.__version__.split(".")[:3] if x.isdigit())
    if v < (2, 0, 4) and int(np.__version__.split(".")[0]) >= 2:
        sys.exit(f"Shapely {shapely.__version__} tidak kompatibel dengan numpy {np.__version__} (bisa crash "
                 "'access violation'). Jalankan: python -m pip install -U \"shapely>=2.0.6\"")
    try:
        import skimage  # noqa: F401
    except ImportError:
        sys.exit("Butuh scikit-image. Jalankan: python -m pip install scikit-image")


def edge_strength(reg, E):
    """Untuk setiap piksel garis watershed (reg == 0 di dalam area), pasangan region tetangga (a < b)
    dan rata-rata E di sepanjang garis itu. Return dict {(a, b): (jumlah E, jumlah piksel)}."""
    H, W = reg.shape
    pad = np.pad(reg, 1)
    line = reg == 0
    ys, xs = np.nonzero(line)
    if len(ys) == 0:
        return np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0)
    nb = np.stack([pad[ys + 1 + dy, xs + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx], 1).astype(np.int64)
    big = np.iinfo(np.int64).max
    nbm = np.where(nb > 0, nb, big)
    a = nbm.min(1)
    b = np.where(nb > 0, nb, 0).max(1)
    ok = (a != big) & (b > 0) & (a != b)
    a, b, e = a[ok].astype(np.int64), b[ok].astype(np.int64), E[ys[ok], xs[ok]]
    if len(a) == 0:
        return np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0)
    key = a * (int(reg.max()) + 1) + b
    uk, inv = np.unique(key, return_inverse=True)
    s = np.bincount(inv, weights=e)
    c = np.bincount(inv)
    n = int(reg.max()) + 1
    return np.stack([uk // n, uk % n], 1), s, c


def segment(pb, pbr, pc, a, stats):
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, label
    from scipy.ndimage import maximum as nd_maximum
    from skimage.segmentation import watershed

    E = np.maximum(pbr, pc)
    body = pb > a.t_body
    S = binary_fill_holes(body | (E > a.t_line))
    empty = np.zeros(pb.shape, np.int32), np.zeros(pb.shape, np.uint8)
    if not S.any():
        return empty
    # inti region: puncak jarak-ke-garis di area tanpa garis. Satu inti per "badan" rumah, juga kalau
    # garis di antaranya putus (celah garis = leher sempit -> jarak kecil -> dua puncak terpisah).
    from skimage.morphology import h_maxima
    free = S & (E < a.t_core)
    if not free.any():
        return empty
    dt = distance_transform_edt(free)
    core, nc = label(h_maxima(dt, a.h_core / a.gsd).astype(bool) & free)
    if nc == 0:
        return empty
    # relief: garis model (dominan) + sedikit -jarak, supaya di area datar (celah garis) batas jatuh di leher
    relief = E + a.w_dist * (1 - dt / max(float(dt.max()), 1e-6))
    reg = watershed(relief, markers=core, mask=S, connectivity=1, watershed_line=True)
    # bagian S tanpa inti sama sekali (bangunan kecil yang seluruhnya garis) -> region sendiri
    rest, nr = label(S & (reg == 0) & ~_touch(reg), structure=C4)
    if nr:
        reg = np.where(rest > 0, rest + reg.max(), reg)
    n0 = int(reg.max())
    stats["region"] = stats.get("region", 0) + n0

    # gabung region yang batasnya lemah (union-find, dari yang paling lemah)
    pairs, s, c = edge_strength(np.where(S, reg, -1), E)
    parent = np.arange(n0 + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(pairs):
        mean = s / np.maximum(c, 1)
        long_enough = c >= a.min_edge_px
        for k in np.argsort(mean):
            if mean[k] >= a.t_edge:
                break
            if not long_enough[k]:
                continue
            ra, rb = find(pairs[k, 0]), find(pairs[k, 1])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        roots = np.array([find(i) for i in range(n0 + 1)])
        reg = roots[reg]
        stats["gabung"] = stats.get("gabung", 0) + int((roots[1:] != np.arange(1, n0 + 1)).sum())

    # kelas region: bangunan kalau sebagian besar body; region tipis/kecil dibagi ke tetangga
    lab_ids, reg = np.unique(reg, return_inverse=True)
    reg = reg.reshape(pb.shape).astype(np.int32)
    if lab_ids[0] != 0:  # pastikan 0 = garis/latar
        reg += 1
    n = int(reg.max())
    area = np.bincount(reg.ravel(), minlength=n + 1)
    frac = np.bincount(reg.ravel(), weights=body.ravel(), minlength=n + 1) / np.maximum(area, 1)
    width = 2 * np.asarray(nd_maximum(distance_transform_edt(reg > 0), reg, index=np.arange(n + 1))) * a.gsd
    big = (area * a.gsd ** 2 >= a.min_area) & (width >= a.min_width)
    keep = (frac >= a.min_frac) & big
    keep[0] = False
    small_body = (frac >= a.min_frac) & ~big
    small_body[0] = False
    lab = np.where(keep[reg], reg, 0).astype(np.int32)
    stats["bangunan"] = stats.get("bangunan", 0) + int(keep.sum())

    # garis batas + region kecil berbody -> bangunan terdekat (dinding bersama)
    give = S & (lab == 0) & ((reg == 0) | small_body[reg])
    if give.any() and (lab > 0).any():
        d, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
        ok = give & (d <= a.wall / a.gsd)
        lab[ok] = lab[iy[ok], ix[ok]]

    # raster batas: garis yang benar-benar memisahkan dua bangunan berbeda
    pad = np.pad(lab, 1)
    diff = np.zeros(lab.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        nbr = pad[1 + dy:1 + dy + lab.shape[0], 1 + dx:1 + dx + lab.shape[1]]
        diff |= (lab > 0) & (nbr > 0) & (nbr != lab)
    batas = np.where(diff, np.clip(E * 255, 1, 255), 0).astype(np.uint8)
    return lab, batas


def _touch(reg):
    """Piksel garis watershed yang bersebelahan dengan region (bukan area tanpa inti)."""
    from scipy.ndimage import maximum_filter
    return maximum_filter(reg, size=3) > 0


def to_polygon(gj):
    """GeoJSON dari rasterio.features.shapes -> Polygon valid, atau None kalau gagal."""
    from shapely.geometry import Polygon
    try:
        rings = gj["coordinates"]
        g = Polygon([(float(c[0]), float(c[1])) for c in rings[0]],
                    [[(float(c[0]), float(c[1])) for c in r] for r in rings[1:] if len(r) >= 4])
        if not g.is_valid:
            g = g.buffer(0)
        return g if not g.is_empty else None
    except Exception:
        return None


def fill_small_holes(g, max_area):
    from shapely.geometry import Polygon
    if max_area <= 0 or not g.interiors:
        return g
    return Polygon(g.exterior, [r for r in g.interiors if Polygon(r).area > max_area])


def main():
    ap = argparse.ArgumentParser(description="prob U-Net v2 -> bangunan dari puncak garis (OWT-UCM)")
    ap.add_argument("--prob", required=True, help="*_prob.tif 3 band dari prediksi_unet_v2(_1).py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--area", default=None, help="opsional: batasi ke poligon area")
    ap.add_argument("--t-body", type=float, default=0.5)
    ap.add_argument("--t-line", type=float, default=0.3, help="garis > ini ikut jadi area bangunan")
    ap.add_argument("--t-core", type=float, default=0.2, help="inti region = area dengan garis < ini")
    ap.add_argument("--h-core", type=float, default=0.2,
                    help="m; beda jarak minimum agar dua puncak jadi inti terpisah (badan rumah)")
    ap.add_argument("--w-dist", type=float, default=0.1, help="bobot jarak di relief watershed (garis = 1)")
    ap.add_argument("--t-edge", type=float, default=0.4,
                    help="batas dengan rata-rata garis < ini dihapus (region digabung). Naikkan kalau rumah "
                         "terbelah, turunkan kalau rumah dempet menyatu")
    ap.add_argument("--min-edge-px", type=int, default=1)
    ap.add_argument("--min-frac", type=float, default=0.5)
    ap.add_argument("--min-area", type=float, default=4.0)
    ap.add_argument("--min-width", type=float, default=1.0)
    ap.add_argument("--wall", type=float, default=1.0)
    ap.add_argument("--fill-holes", type=float, default=25.0)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--margin", type=int, default=512)
    a = ap.parse_args()
    check_env()

    import geopandas as gpd
    import rasterio
    from rasterio.features import geometry_mask, shapes
    from rasterio.windows import Window
    from shapely.geometry import Point
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union

    t0 = time.time()
    src = rasterio.open(a.prob)
    if src.count != 3:
        sys.exit(f"{a.prob} bukan prob 3 band (body, border, contact).")
    a.gsd = abs(src.transform.a)
    W, H = src.width, src.height
    region = None
    if a.area:
        ar = gpd.read_file(a.area).to_crs(src.crs)
        region = unary_union(list(ar.geometry.make_valid()))
    print(f"[prob] {a.prob}: {W}x{H} px, {a.gsd:.3f} m/px")
    bpath = os.path.splitext(a.out)[0] + "_batas.tif"
    bprof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=src.crs, transform=src.transform,
                 compress="lzw", tiled=True, blockxsize=256, blockysize=256, nodata=0, BIGTIFF="IF_NEEDED")
    chunks = [(cx, cy) for cy in range(0, H, a.chunk) for cx in range(0, W, a.chunk)]
    print(f"[proses] {len(chunks)} potongan {a.chunk} px (margin {a.margin} px)", flush=True)
    geoms, scores = [], []
    stats = {"gagal": 0}
    with rasterio.open(bpath, "w", **bprof) as bdst:
        for k, (cx, cy) in enumerate(chunks):
            core = Window(cx, cy, min(a.chunk, W - cx), min(a.chunk, H - cy))
            x0, y0 = max(0, cx - a.margin), max(0, cy - a.margin)
            x1, y1 = min(W, cx + a.chunk + a.margin), min(H, cy + a.chunk + a.margin)
            w = Window(x0, y0, x1 - x0, y1 - y0)
            q = src.read(window=w)
            if (q[0] > 0).any():
                p = np.where(q > 0, (q.astype(np.float32) - 1) / 254, 0).astype(np.float32)
                tf = src.window_transform(w)
                if region is not None:
                    p[:, geometry_mask([region], out_shape=p.shape[1:], transform=tf)] = 0
                lab, batas = segment(p[0], p[1], p[2], a, stats)
                ys, xs = cy - y0, cx - x0
                bdst.write(batas[ys:ys + int(core.height), xs:xs + int(core.width)][None], window=core)
                if lab.any():
                    ctf = src.window_transform(core)
                    core_box = sbox(ctf.c, ctf.f + core.height * ctf.e, ctf.c + core.width * ctf.a, ctf.f)
                    nl = int(lab.max()) + 1
                    cnt = np.bincount(lab.ravel(), minlength=nl)
                    ssum = np.bincount(lab.ravel(), weights=p[0].ravel(), minlength=nl)
                    parts = {}
                    for gj, v in shapes(lab, mask=lab > 0, transform=tf):
                        g = to_polygon(gj)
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
                        g = fill_small_holes(g, a.fill_holes)
                        if g.area < a.min_area:
                            continue
                        c = g.centroid
                        if core_box.contains(Point(c.x, c.y)):
                            geoms.append(g)
                            scores.append(round(float(ssum[v] / max(1, cnt[v])), 3))
            el = time.time() - t0
            print(f"  {k + 1}/{len(chunks)} potongan, {len(geoms)} bangunan, {el:.0f}s, "
                  f"sisa ±{el / (k + 1) * (len(chunks) - k - 1):.0f}s", flush=True)

    d = gpd.GeoDataFrame({"id": np.arange(1, len(geoms) + 1), "score": scores}, geometry=geoms, crs=src.crs)
    d["area_m2"] = d.geometry.area.round(2)
    if os.path.exists(a.out):
        os.remove(a.out)
    d.to_file(a.out, driver="GPKG", layer="bangunan")
    print(f"\n[region] {stats.get('region', 0)} region awal, {stats.get('gabung', 0)} digabung "
          f"(batas lemah < {a.t_edge}), {stats.get('bangunan', 0)} jadi bangunan")
    if stats["gagal"]:
        print(f"[peringatan] {stats['gagal']} potongan poligon gagal dikonversi")
    print(f"[hasil] {len(d)} bangunan (raw) -> {a.out}")
    print(f"[hasil] garis batas antar bangunan -> {bpath}  (nilai = kekuatan garis model x 255)")
    print(f"Selesai dalam {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
