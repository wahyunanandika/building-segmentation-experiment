#!/usr/bin/env python3
"""
regularisasi_ruas.py  —  regularisasi siku (rectangular) TANPA merusak dinding bersama rumah dempet.

Dasar (lihat Dokumentasi, Bab regularisasi):
  - Girard dkk., CVPR 2021 (Frame Field Learning): poligonisasi pada GRAF garis (skeleton graph), tiap
    ruas antar titik pertemuan disimpan sekali, sehingga dinding bersama dipakai ulang oleh kedua bangunan.
  - Konsistensi orientasi bangunan bertetangga (kelompok bertetangga diberi arah yang sama).

Langkah:
  1. Coverage dibersihkan (shapely.coverage_clean): dinding bersama identik, celah < --gap m ditutup.
  2. Arah utama tiap bangunan (rata-rata arah tepi, modulo 90 derajat), lalu diselaraskan dengan tetangga
     yang arahnya beda < --neighbor-deg derajat.
  3. Semua batas dipecah jadi RUAS antar titik pertemuan dinding (satu salinan per dinding bersama).
  4. Tiap ruas: disederhanakan (--simplify m), tiap segmen diputar ke arah utama / tegak lurus (atau 45 derajat)
     bangunan pemiliknya kalau bedanya < --max-dev derajat, sudut baru = perpotongan segmen berurutan.
     Titik pertemuan dinding TIDAK dipindah -> topologi aman. Ruas yang hasilnya aneh (memotong ruas lain,
     sudut meleset jauh) dikembalikan ke versi sederhana.
  5. Poligon disusun ulang dari ruas (polygonize) dan dikembalikan ke bangunannya masing-masing.
  Bangunan yang berdiri sendiri (tidak menempel siapa pun) diregularisasi dengan buildingregulariser.

Output: <out>.gpkg layer bangunan (atribut asli + area_m2 + reg_iou = IoU terhadap bentuk sebelum regularisasi).

Contoh:
  python regularisasi_ruas.py --in "<folder>\\unet_margahayu_skeleton_raw.gpkg" --out "<folder>\\unet_margahayu_siku.gpkg"
"""
import argparse
import math
import sys
import time

import numpy as np


# ----------------------------------------------------------------------------- geometri dasar
def largest_polygon(g):
    import shapely
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]
    return max(parts, key=lambda p: p.area) if parts else None


def edge_orientation(poly, simplify):
    """Arah utama poligon (radian, 0..pi/2): rata-rata arah tepi berbobot panjang, modulo 90 derajat."""
    p = poly.simplify(simplify)
    c = np.asarray(p.exterior.coords)
    v = np.diff(c, axis=0)
    L = np.hypot(v[:, 0], v[:, 1])
    if L.sum() == 0:
        return 0.0, 0.0
    a = np.arctan2(v[:, 1], v[:, 0])
    s, k = (L * np.sin(4 * a)).sum(), (L * np.cos(4 * a)).sum()
    th = (math.atan2(s, k) / 4) % (math.pi / 2)
    strength = math.hypot(s, k) / L.sum()  # 1 = semua tepi siku terhadap th
    return th, strength


def angdiff(a, b, period):
    d = (a - b) % period
    return min(d, period - d)


def line_intersect(p, a, q, b):
    """Perpotongan garis (titik p, arah sudut a) dan (titik q, arah sudut b). None kalau sejajar."""
    d1 = np.array([math.cos(a), math.sin(a)])
    d2 = np.array([math.cos(b), math.sin(b)])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    w = q - p
    t = (w[0] * d2[1] - w[1] * d2[0]) / den
    return p + t * d1


def project(pt, p, a):
    d = np.array([math.cos(a), math.sin(a)])
    return p + np.dot(pt - p, d) * d


# ----------------------------------------------------------------------------- regularisasi satu ruas
DIAG_DEV = math.radians(7.5)  # sudut 45 derajat hanya kalau segmen memang hampir diagonal


def snap_angle(a, cands, max_dev):
    """Sudut segmen a (radian, modulo pi) ke kandidat terdekat kalau beda < max_dev.
    cands: list (sudut, diagonal?)."""
    best, bd = None, None
    for c, diag in cands:
        d = angdiff(a, c, math.pi)
        if d <= (DIAG_DEV if diag else max_dev) and (bd is None or d < bd):
            best, bd = c, d
    return (best % math.pi, True) if best is not None else (a % math.pi, False)


def clean_chain(pts, closed):
    """Buang vertex yang membuat duri (arah berbalik) atau hampir lurus (> 170 derajat) di dalam ruas.
    Titik ujung ruas terbuka (titik pertemuan dinding) tidak pernah dibuang."""
    pts = [np.asarray(p, float) for p in pts]
    if closed and len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    changed = True
    while changed and len(pts) > (3 if closed else 2):
        changed = False
        rng = range(len(pts)) if closed else range(1, len(pts) - 1)
        for i in rng:
            p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            v1, v2 = p0 - p1, p2 - p1
            n1, n2 = np.hypot(*v1), np.hypot(*v2)
            if n1 < 1e-6 or n2 < 1e-6:
                del pts[i]
                changed = True
                break
            ang = math.degrees(math.acos(max(-1.0, min(1.0, np.dot(v1, v2) / (n1 * n2)))))
            if ang < 20 or ang > 170:
                del pts[i]
                changed = True
                break
    if closed:
        pts.append(pts[0])
    return np.array(pts)


def regularize_arc(coords, cands, a, closed):
    """coords: (n,2) titik ruas (sudah disederhanakan). Return koordinat baru atau None (gagal)."""
    pts = np.asarray(coords, float)
    if closed:
        pts = pts[:-1]
    n = len(pts)
    nseg = n if closed else n - 1
    if not closed and nseg == 1:
        return pts.copy(), 0
    if nseg < 3 and closed:
        return None, 0
    groups = []  # [angle, snapped, sum_w, sum_wx(2), first_seg, last_seg]
    for i in range(nseg):
        p, q = pts[i], pts[(i + 1) % n]
        v = q - p
        L = math.hypot(v[0], v[1])
        if L < 1e-9:
            continue
        ang, ok = snap_angle(math.atan2(v[1], v[0]) % math.pi, cands, a.max_dev_rad)
        if not ok and L < a.min_seg:  # segmen pendek miring (sudut terpotong piksel) -> ikut arah utama
            ang, ok = snap_angle(math.atan2(v[1], v[0]) % math.pi, [c for c in cands if not c[1]], math.pi)
        mid = (p + q) / 2
        if groups and ok and groups[-1][1] and angdiff(groups[-1][0], ang, math.pi) < 1e-9:
            g = groups[-1]
            g[2] += L
            g[3] = g[3] + L * mid
            g[5] = i
        else:
            groups.append([ang, ok, L, L * mid, i, i])
    if closed and len(groups) > 1 and groups[0][1] and groups[-1][1] and \
            angdiff(groups[0][0], groups[-1][0], math.pi) < 1e-9:
        g0, gl = groups[0], groups.pop()
        g0[2] += gl[2]
        g0[3] = g0[3] + gl[3]
        g0[4] = gl[4]
    m = len(groups)
    n_un = sum(1 for g in groups if not g[1])
    if closed and m < 3:
        return None, n_un
    anchors = [g[3] / g[2] for g in groups]
    if not closed:
        anchors[0] = pts[0]
        anchors[-1] = pts[-1]
        if m == 1:
            return np.array([pts[0], pts[-1]]), n_un
    tol_move = a.max_move
    out = [] if closed else [pts[0]]
    rng = range(m) if closed else range(m - 1)
    for j in rng:
        g1, g2 = groups[j], groups[(j + 1) % m]
        joint = pts[(g1[5] + 1) % n]  # titik asli di antara dua kelompok
        x = line_intersect(anchors[j], g1[0], anchors[(j + 1) % m], g2[0])
        if x is None or np.hypot(*(x - joint)) > tol_move:
            # sejajar atau perpotongan terlalu jauh: sambung dengan dua proyeksi (tangga tegak lurus)
            x1 = project(joint, anchors[j], g1[0])
            x2 = project(joint, anchors[(j + 1) % m], g2[0])
            if np.hypot(*(x1 - joint)) > tol_move or np.hypot(*(x2 - joint)) > tol_move:
                return None, n_un
            out += [x1, x2]
        else:
            out.append(x)
    if not closed:
        out.append(pts[-1])
    out = clean_chain(out, closed)
    if closed and len(out) < 4:
        return None, n_un
    return out, n_un


def end_lines(coords, cands, max_dev):
    """Garis (sudut, titik) segmen pertama dan terakhir ruas terbuka setelah diputar ke arah utama.
    Segmen kolinear berurutan digabung; titik = rata-rata tengah segmen berbobot panjang."""
    pts = np.asarray(coords, float)
    segs = []
    for i in range(len(pts) - 1):
        v = pts[i + 1] - pts[i]
        L = math.hypot(v[0], v[1])
        if L < 1e-9:
            continue
        ang, ok = snap_angle(math.atan2(v[1], v[0]) % math.pi, cands, max_dev)
        segs.append((ang, ok, L, (pts[i] + pts[i + 1]) / 2))
    if not segs:
        return None, None

    def merged(seq):
        ang, ok, W, M = seq[0][0], seq[0][1], 0.0, np.zeros(2)
        for sg in seq:
            if sg[1] and ok and angdiff(sg[0], ang, math.pi) < 1e-9:
                W += sg[2]
                M = M + sg[2] * sg[3]
            elif W == 0:
                W, M = sg[2], sg[2] * sg[3]
                break
            else:
                break
        return (ang, ok, M / W)
    return merged(segs), merged(segs[::-1])


def solve_node(P, lines, max_move):
    """Titik yang paling dekat ke semua garis (kuadrat terkecil), sedikit ditarik ke posisi asal."""
    A = 0.01 * np.eye(2)
    b = 0.01 * P
    n_ok = 0
    for ang, ok, q in lines:
        if not ok:
            continue
        nrm = np.array([-math.sin(ang), math.cos(ang)])
        A += np.outer(nrm, nrm)
        b += nrm * np.dot(nrm, q)
        n_ok += 1
    if n_ok == 0:
        return P
    x = np.linalg.solve(A, b)
    return x if np.hypot(*(x - P)) <= max_move else P


# ----------------------------------------------------------------------------- utama
def corner_ratio(geoms, allow45):
    ok = tot = 0
    targets = [90, 270] + ([45, 135, 225, 315] if allow45 else [])
    for p in geoms:
        if p is None or p.is_empty:
            continue
        c = np.asarray(p.exterior.coords)[:-1]
        if len(c) < 3:
            continue
        v1, v2 = np.roll(c, 1, 0) - c, np.roll(c, -1, 0) - c
        ang = np.degrees(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))) % 360
        ang = ang[np.abs(ang - 180) > 10]  # titik lurus (mis. pertemuan dinding tetangga) bukan sudut
        tot += len(ang)
        ok += int(np.sum(np.min([np.abs(ang - t) for t in targets], axis=0) < 5))
    return ok / max(tot, 1)


def main():
    ap = argparse.ArgumentParser(description="regularisasi siku per ruas dinding (dinding bersama tetap rapat)")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--layer", default="bangunan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--simplify", type=float, default=0.3, help="m; penyederhanaan ruas sebelum diluruskan")
    ap.add_argument("--max-dev", type=float, default=25.0, help="derajat; segmen yang beda lebih jauh tidak diputar")
    ap.add_argument("--max-move", type=float, default=1.0, help="m; sudut baru maks bergeser sejauh ini")
    ap.add_argument("--min-seg", type=float, default=0.8,
                    help="m; segmen miring lebih pendek dari ini dipaksa ikut arah utama (sudut tajam)")
    ap.add_argument("--node-move", type=float, default=0.5, help="m; titik pertemuan dinding maks digeser sejauh ini")
    ap.add_argument("--neighbor-deg", type=float, default=10.0, help="derajat; arah tetangga yang diselaraskan")
    ap.add_argument("--no-45", dest="allow45", action="store_false", help="jangan izinkan sudut 45 derajat")
    ap.add_argument("--gap", type=float, default=0.15, help="m; celah antar rumah yang ditutup saat dibersihkan")
    ap.add_argument("--min-area", type=float, default=1.0)
    ap.add_argument("--fin", type=float, default=0.3,
                    help="m; pita lebih tipis dari 2 x ini (sirip sisa raster) dipindah/dibuang; 0 = mati")
    a = ap.parse_args()
    a.max_dev_rad = math.radians(a.max_dev)

    import geopandas as gpd
    import shapely
    from shapely.geometry import LineString

    t0 = time.time()
    print(f"[shapely] {shapely.__version__}, GEOS {'.'.join(map(str, shapely.geos_version))}")
    if not hasattr(shapely, "coverage_clean"):
        sys.exit("Butuh shapely >= 2.2 (coverage_clean). Jalankan: python -m pip install -U shapely")
    d = gpd.read_file(a.inp, layer=a.layer)
    n0 = len(d)
    g = np.array([largest_polygon(shapely.make_valid(x)) if not x.is_valid else largest_polygon(x)
                  for x in d.geometry.values], dtype=object)
    keep = np.array([x is not None for x in g])
    d, g = d[keep].reset_index(drop=True), g[keep]
    g = shapely.set_precision(g, 0.001)
    g = np.array([largest_polygon(x) for x in shapely.coverage_clean(g, gap_width=a.gap)], dtype=object)
    ok = np.array([x is not None for x in g])
    d, g = d[ok].reset_index(drop=True), g[ok]
    # sirip tipis (pita < 2 x --fin m yang menempel di bangunan lain, sisa pita tepi dari raster) dipindah ke
    # tetangga dengan batas bersama terpanjang; sirip di sisi luar dibuang
    if a.fin > 0:
        from shapely import BufferJoinStyle
        js = BufferJoinStyle.mitre
        opened = shapely.intersection(shapely.buffer(shapely.buffer(g, -a.fin, join_style=js), a.fin, join_style=js), g)
        fins = shapely.difference(g, opened)
        tree0 = shapely.STRtree(g)
        add = [[] for _ in range(len(g))]
        n_fin = n_moved = 0
        for i in range(len(g)):
            if fins[i] is None or fins[i].is_empty or opened[i] is None or opened[i].is_empty:
                continue
            strips = []
            for piece in shapely.get_parts(fins[i]):
                if piece.area < 0.3:
                    continue
                rect = np.asarray(piece.minimum_rotated_rectangle.exterior.coords)
                e = np.hypot(*np.diff(rect[:3], axis=0).T)
                if e.max() < 3 * max(e.min(), 1e-6) or e.max() < 2.0:
                    continue  # bukan pita panjang (mis. gerigi piksel di sudut) -> tetap milik bangunan ini
                strips.append(piece)
            if not strips:
                continue
            for piece in strips:
                n_fin += 1
                best, bl = None, 0.0
                for j in tree0.query(piece, predicate="intersects"):
                    if j == i:
                        continue
                    L = shapely.length(shapely.intersection(shapely.boundary(piece), shapely.boundary(opened[j])))
                    if L > bl:
                        best, bl = int(j), L
                if best is not None and bl > 0.5 * a.fin:
                    add[best].append(piece)
                    n_moved += 1
            g[i] = largest_polygon(shapely.difference(g[i], shapely.union_all(strips)))
        for j, ps in enumerate(add):
            if ps and g[j] is not None:
                g[j] = largest_polygon(shapely.union_all([g[j]] + ps))
        ok = np.array([x is not None for x in g])
        d, g = d[ok].reset_index(drop=True), g[ok]
        g = np.array([largest_polygon(x) for x in shapely.coverage_clean(g, gap_width=a.gap)], dtype=object)
        ok = np.array([x is not None for x in g])
        d, g = d[ok].reset_index(drop=True), g[ok]
        print(f"[sirip] {n_fin} pita tipis, {n_moved} dipindah ke tetangga, sisanya (sisi luar) dibuang", flush=True)
    N = len(g)
    print(f"[input] {n0} bangunan -> {N} setelah coverage dibersihkan "
          f"(valid: {bool(shapely.coverage_is_valid(g))}) ({time.time() - t0:.0f}s)", flush=True)

    # --- tetangga + arah utama
    tree = shapely.STRtree(g)
    i1, i2 = tree.query(g, predicate="touches")
    nb = [[] for _ in range(N)]
    for x, y in zip(i1, i2):
        if x != y:
            nb[x].append(y)
    th = np.zeros(N)
    st = np.zeros(N)
    for i in range(N):
        th[i], st[i] = edge_orientation(g[i], a.simplify)
    lim = math.radians(a.neighbor_deg)
    th2 = th.copy()
    for i in range(N):  # selaraskan dengan tetangga yang arahnya mirip (rata-rata vektor 4*theta)
        ss, kk = st[i] * math.sin(4 * th[i]), st[i] * math.cos(4 * th[i])
        for j in nb[i]:
            if angdiff(th[i], th[j], math.pi / 2) < lim:
                ss += st[j] * math.sin(4 * th[j])
                kk += st[j] * math.cos(4 * th[j])
        th2[i] = (math.atan2(ss, kk) / 4) % (math.pi / 2)
    th = th2
    iso = np.array([len(x) == 0 for x in nb])
    print(f"[arah] {N - iso.sum()} bangunan menempel tetangga, {iso.sum()} berdiri sendiri", flush=True)

    def cands_for(owners):
        c = []
        for o in owners:
            base = [(th[o], False), (th[o] + math.pi / 2, False)]
            if a.allow45:
                base += [(th[o] + math.pi / 4, True), (th[o] + 3 * math.pi / 4, True)]
            c += base
        return c

    # --- ruas antar titik pertemuan (hanya dari bangunan yang menempel)
    t = time.time()
    lines = shapely.union_all(shapely.boundary(g[~iso])) if (~iso).any() else None
    arcs = list(shapely.get_parts(shapely.line_merge(lines))) if lines is not None else []
    gtree = shapely.STRtree(g)
    arc_c, arc_cands = [], []
    for arc in arcs:
        mid = arc.interpolate(0.5, normalized=True)
        owners = [int(o) for o in gtree.query(mid, predicate="dwithin", distance=1e-3)]
        c = np.asarray(arc.simplify(a.simplify).coords)
        if arc.is_ring and len(c) < 4:
            c = np.asarray(arc.coords)
        arc_c.append(c)
        arc_cands.append(cands_for(owners))
    # titik pertemuan dinding digeser ke perpotongan ruas-ruas yang sudah diluruskan (maks --node-move m),
    # posisi baru dipakai bersama oleh semua ruas di titik itu -> topologi tetap utuh
    node_lines, node_inc = {}, {}
    for ai, (c, cd, arc) in enumerate(zip(arc_c, arc_cands, arcs)):
        if arc.is_ring:
            continue
        k0, k1 = tuple(np.round(c[0], 4)), tuple(np.round(c[-1], 4))
        node_inc.setdefault(k0, []).append(c[1])
        node_inc.setdefault(k1, []).append(c[-2])
        l0, l1 = end_lines(c, cd, a.max_dev_rad)
        if l0 is None:
            continue
        node_lines.setdefault(k0, []).append(l0)
        node_lines.setdefault(k1, []).append(l1)

    def node_ok(old, new, nbrs):
        """Geser titik hanya kalau urutan dan sudut ruas-ruas yang bertemu di situ tetap wajar."""
        dirs_new, dirs_old = [], []
        for q in nbrs:
            vo, vn = q - old, q - new
            if np.hypot(*vn) < 0.05:  # titik baru menimpa vertex tetangga
                return False
            ao, an = math.atan2(vo[1], vo[0]), math.atan2(vn[1], vn[0])
            if angdiff(ao, an, 2 * math.pi) > math.radians(60):  # arah ruas berbalik/berubah drastis
                return False
            dirs_new.append(an)
        for i in range(len(dirs_new)):
            for j in range(i + 1, len(dirs_new)):
                if angdiff(dirs_new[i], dirs_new[j], 2 * math.pi) < math.radians(15):
                    return False
        return True

    node_new = {}
    for k, v in node_lines.items():
        P = np.array(k)
        x = solve_node(P, v, a.node_move)
        node_new[k] = x if node_ok(P, x, node_inc.get(k, [])) else P
    moved = sum(1 for k, v in node_new.items() if np.hypot(*(v - np.array(k))) > 1e-4)
    for c, arc in zip(arc_c, arcs):
        if arc.is_ring:
            continue
        c[0] = node_new.get(tuple(np.round(c[0], 4)), c[0])
        c[-1] = node_new.get(tuple(np.round(c[-1], 4)), c[-1])
    print(f"[titik] {len(node_new)} titik pertemuan, {moved} digeser", flush=True)
    new_arcs, n_fail = [], 0
    simple_arcs = [LineString(c) for c in arc_c]
    for c, cd, arc in zip(arc_c, arc_cands, arcs):
        closed = arc.is_ring
        best = None
        for k in (1, 2, 3):  # segmen bergerigi yang tidak bisa diputar -> coba sederhanakan lebih kuat
            if k == 1:
                ck = c
            else:
                ck = np.asarray(arc.simplify(a.simplify * k).coords).copy()
                if closed and len(ck) < 4:
                    break
                if not closed:
                    ck[0], ck[-1] = c[0], c[-1]
            r, nun = regularize_arc(ck, cd, a, closed)
            if r is not None and (best is None or nun < best[1]):
                best = (r, nun)
            if best is not None and best[1] == 0:
                break
        if best is None:
            n_fail += 1
            new_arcs.append(LineString(c))
        else:
            new_arcs.append(LineString(best[0]))
    # ruas yang hasilnya memotong ruas lain / tidak sederhana -> versi sederhana
    for _ in range(3):
        bad = set()
        at = shapely.STRtree(new_arcs)
        for pred in ("crosses", "overlaps"):  # memotong atau menumpuk (kolinear) ruas lain
            x1, x2 = at.query(new_arcs, predicate=pred)
            for p, q in zip(x1, x2):
                if p != q:
                    bad.add(int(p))
                    bad.add(int(q))
        for i, ln in enumerate(new_arcs):
            if not ln.is_simple:
                bad.add(i)
        bad = {i for i in bad if not new_arcs[i].equals(simple_arcs[i])}
        if not bad:
            break
        for i in bad:
            new_arcs[i] = simple_arcs[i]
        n_fail += len(bad)
    print(f"[ruas] {len(arcs)} ruas, {n_fail} dikembalikan ke versi sederhana ({time.time() - t:.0f}s)", flush=True)

    # --- susun ulang poligon dari ruas
    t = time.time()
    out = g.copy()
    if arcs:
        faces = np.array(shapely.get_parts(shapely.polygonize([shapely.union_all(new_arcs)])))
        ft = shapely.STRtree(g)
        fi, gi = ft.query(faces, predicate="intersects")
        inter = shapely.area(shapely.intersection(faces[fi], g[gi]))
        best = {}
        for f_, g_, ar in zip(fi, gi, inter):
            if ar > best.get(f_, (None, 0))[1]:
                best[f_] = (g_, ar)
        parts = {}
        farea = shapely.area(faces)
        for f_, (g_, ar) in best.items():
            if ar >= 0.5 * farea[f_]:
                parts.setdefault(g_, []).append(faces[f_])
        for g_, ps in parts.items():
            if not iso[g_]:
                u = largest_polygon(shapely.union_all(ps))
                if u is not None:
                    out[g_] = u
    # bangunan berdiri sendiri: buildingregulariser
    if iso.any():
        try:
            from buildingregulariser import regularize_geodataframe
            sub = gpd.GeoDataFrame({"_i": np.flatnonzero(iso)}, geometry=list(g[iso]), crs=d.crs)
            r = regularize_geodataframe(sub, parallel_threshold=1.0, simplify_tolerance=a.simplify,
                                        allow_45_degree=a.allow45, allow_circles=False, num_cores=1)
            for i_, geom in zip(r["_i"].values, r.geometry.values):
                p = largest_polygon(geom)
                if p is not None:
                    out[i_] = p
        except ImportError:
            print("[peringatan] buildingregulariser belum terpasang; bangunan berdiri sendiri hanya disederhanakan "
                  "(python -m pip install buildingregulariser)")
            for i_ in np.flatnonzero(iso):
                out[i_] = g[i_].simplify(a.simplify)
    print(f"[susun] selesai ({time.time() - t:.0f}s)", flush=True)

    # --- cek + tulis
    area = shapely.area(out)
    iou = shapely.area(shapely.intersection(out, g)) / np.maximum(shapely.area(shapely.union(out, g)), 1e-9)
    keepo = area >= a.min_area
    res = d[keepo].copy()
    res = res.set_geometry(gpd.GeoSeries(list(out[keepo]), index=res.index, crs=d.crs))
    res["area_m2"] = res.geometry.area.round(2)
    res["reg_iou"] = np.round(iou[keepo], 3)
    gv = res.geometry.values
    tt = shapely.STRtree(gv)
    p1, p2 = tt.query(gv, predicate="overlaps")
    ov = sum(1 for x, y in zip(p1, p2) if x < y and gv[x].intersection(gv[y]).area > 0.01)
    print(f"[cek] {len(res)} bangunan (dibuang {n0 - len(res)}), coverage valid: {bool(shapely.coverage_is_valid(gv))}, "
          f"tumpang tindih > 0,01 m2: {ov}, invalid: {int(np.sum(~shapely.is_valid(gv)))}")
    print(f"[cek] sudut siku{'/45' if a.allow45 else ''}: sebelum (disederhanakan {a.simplify} m) "
          f"{corner_ratio([x.simplify(a.simplify) for x in g], a.allow45):.1%} -> "
          f"sesudah {corner_ratio(gv, a.allow45):.1%}; IoU terhadap bentuk awal: median {np.median(iou):.3f}, "
          f"5% terendah {np.percentile(iou, 5):.3f}")
    res.to_file(a.out, driver="GPKG", layer=a.layer)
    print(f"[hasil] {a.out} | {a.layer}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
