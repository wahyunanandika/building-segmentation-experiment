#!/usr/bin/env python3
"""
regularisasi_ruas_v2.py  —  menjalankan regularisasi_ruas.py (TIDAK diubah) per blok wilayah, otomatis.

Kenapa: di data sangat besar (Bojongsoang C, 110 ribu bangunan) GEOS crash saat memproses semuanya
sekaligus, sedangkan data <= ~46 ribu lolos. Algoritma dan parameternya tetap regularisasi_ruas.py.

Cara kerja (tanpa angka blok yang ditulis tetap):
  1. Kalau jumlah bangunan <= --max-blok: regularisasi_ruas.py dijalankan sekali untuk seluruh data
     (hasil identik dengan menjalankan regularisasi_ruas.py langsung).
  2. Kalau lebih: data dibagi otomatis. Kotak dibelah dua di median titik tengah bangunan, sepanjang sisi
     terpanjang, berulang sampai tiap blok <= --max-blok. Tiap bangunan masuk tepat satu blok
     (berdasarkan titik di dalam poligonnya).
  3. Tiap blok dijalankan di proses Python TERPISAH. Kalau satu blok crash, blok itu dibelah dua lagi
     dan dicoba ulang (sampai --min-blok). Blok yang tetap gagal disalin apa adanya (raw) dan dicatat.
  4. Hasil blok disimpan di folder <out>_blok\\ ; kalau run terputus, run berikutnya melanjutkan blok
     yang belum selesai. Folder dihapus setelah berhasil (kecuali --simpan-blok).
  5. Semua blok digabung ke <out> (layer bangunan) + field `blok`; bangunan raw (gagal) diberi
     reg_status = 'raw'.

Catatan: bangunan yang tepat di garis batas blok diregularisasi terpisah dari tetangganya di blok sebelah,
jadi dinding bersama yang melintasi garis batas bisa tidak rapat. Jumlahnya dicetak di akhir.

Semua opsi regularisasi_ruas.py (--simplify, --max-dev, --fin, ...) bisa ditulis di perintah ini.

Contoh:
  python regularisasi_ruas_v2.py --in "<folder>\\C_skeleton_raw.gpkg" --out "<folder>\\C_skeleton_siku.gpkg"
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def split_blocks(xy, idx, max_n):
    """Belah rekursif di median sepanjang sumbu terpanjang sampai tiap blok <= max_n. Return list indeks."""
    if len(idx) <= max_n:
        return [idx]
    p = xy[idx]
    ax = 0 if np.ptp(p[:, 0]) >= np.ptp(p[:, 1]) else 1
    order = idx[np.argsort(p[:, ax], kind="stable")]
    h = len(order) // 2
    return split_blocks(xy, order[:h], max_n) + split_blocks(xy, order[h:], max_n)


def run_block(runner, src, dst, layer, extra, log):
    if os.path.exists(dst):
        os.remove(dst)
    cmd = [sys.executable, "-X", "faulthandler", runner, "--in", src, "--layer", layer, "--out", dst] + extra
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode == 0 and os.path.exists(dst)


def main():
    ap = argparse.ArgumentParser(description="regularisasi_ruas.py per blok wilayah otomatis",
                                 epilog="Opsi lain diteruskan ke regularisasi_ruas.py.")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--layer", default="bangunan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-blok", type=int, default=25000,
                    help="jumlah bangunan maks per blok (data lebih kecil dijalankan sekali utuh)")
    ap.add_argument("--min-blok", type=int, default=500,
                    help="blok yang crash dibelah lagi sampai ukuran ini; di bawahnya disalin raw")
    ap.add_argument("--simpan-blok", action="store_true", help="jangan hapus folder blok setelah selesai")
    ap.add_argument("--runner", default=os.path.join(HERE, "regularisasi_ruas.py"), help=argparse.SUPPRESS)
    a, extra = ap.parse_known_args()

    import geopandas as gpd
    import pandas as pd
    import shapely

    t0 = time.time()
    if not os.path.exists(a.runner):
        sys.exit(f"regularisasi_ruas.py tidak ditemukan di {a.runner}")
    d = gpd.read_file(a.inp, layer=a.layer)
    N = len(d)
    print(f"[input] {a.inp} | {a.layer}: {N} bangunan", flush=True)

    tmp = os.path.splitext(a.out)[0] + "_blok"
    os.makedirs(tmp, exist_ok=True)

    if N <= a.max_blok:
        print(f"[blok] {N} <= {a.max_blok}: dijalankan sekali utuh", flush=True)
        log = os.path.join(tmp, "utuh.log")
        ok = run_block(a.runner, a.inp, a.out, a.layer, extra, log)
        print(open(log, encoding="utf-8", errors="replace").read())
        if not ok:
            sys.exit(f"Gagal. Log: {log}. Coba lagi dengan --max-blok {max(a.min_blok, N // 2)}")
        if not a.simpan_blok:
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"Total {time.time() - t0:.0f}s")
        return

    pts = shapely.get_coordinates(shapely.point_on_surface(d.geometry.values))
    queue = split_blocks(pts, np.arange(N), a.max_blok)
    print(f"[blok] {N} > {a.max_blok}: dibagi otomatis jadi {len(queue)} blok "
          f"({min(map(len, queue))}–{max(map(len, queue))} bangunan per blok)", flush=True)

    done, failed = [], []
    k = 0
    while queue:
        idx = queue.pop(0)
        key = f"b{k:03d}_{len(idx)}"
        k += 1
        src = os.path.join(tmp, key + "_in.gpkg")
        dst = os.path.join(tmp, key + "_out.gpkg")
        log = os.path.join(tmp, key + ".log")
        # lanjut dari run sebelumnya: blok yang sama (isi identik) dan sudah selesai dilewati
        ids_file = os.path.join(tmp, key + "_ids.npy")
        if os.path.exists(dst) and os.path.exists(ids_file) and np.array_equal(np.load(ids_file), np.sort(idx)):
            print(f"  {key}: sudah selesai sebelumnya, dilewati", flush=True)
            done.append((key, dst))
            continue
        d.iloc[np.sort(idx)].to_file(src, driver="GPKG", layer=a.layer)
        tb = time.time()
        ok = run_block(a.runner, src, dst, a.layer, extra, log)
        if ok:
            np.save(ids_file, np.sort(idx))
            os.remove(src)
            print(f"  {key}: selesai {time.time() - tb:.0f}s  (sisa blok di antrean: {len(queue)})", flush=True)
            done.append((key, dst))
        elif len(idx) // 2 >= a.min_blok:
            halves = split_blocks(pts, idx, max(1, (len(idx) + 1) // 2))
            print(f"  {key}: GAGAL (log {log}) -> dibelah jadi {len(halves)} blok dan dicoba ulang", flush=True)
            queue = halves + queue
        else:
            print(f"  {key}: GAGAL dan sudah < {a.min_blok * 2} bangunan -> disalin raw (log {log})", flush=True)
            failed.append((key, src))

    parts = []
    for key, path in done:
        p = gpd.read_file(path, layer=a.layer)
        p["blok"] = key
        p["reg_status"] = "siku"
        parts.append(p)
    for key, path in failed:
        p = gpd.read_file(path, layer=a.layer)
        p["blok"] = key
        p["reg_status"] = "raw"
        parts.append(p)
    res = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=d.crs)

    # bangunan di garis batas blok yang tumpang tindih dengan bangunan dari blok lain (hanya dilaporkan)
    gv = res.geometry.values
    tree = shapely.STRtree(gv)
    i1, i2 = tree.query(gv, predicate="overlaps")
    bl = res["blok"].values
    cross = [(x, y) for x, y in zip(i1, i2) if x < y and bl[x] != bl[y]]
    ov = sum(1 for x, y in cross if gv[x].intersection(gv[y]).area > 0.01)

    if os.path.exists(a.out):
        os.remove(a.out)
    res.to_file(a.out, driver="GPKG", layer=a.layer)
    print(f"\n[gabung] {len(res)} bangunan dari {len(done)} blok"
          + (f"; {len(failed)} blok GAGAL disalin raw ({sum(len(gpd.read_file(p, layer=a.layer)) for _, p in failed)} "
             f"bangunan, reg_status='raw')" if failed else ""))
    print(f"[batas blok] {ov} pasang bangunan beda blok yang tumpang tindih > 0,01 m2 (di garis batas blok)")
    print(f"[hasil] {a.out} | {a.layer}")
    if not failed and not a.simpan_blok:
        shutil.rmtree(tmp, ignore_errors=True)
    elif failed:
        print(f"[info] folder blok disimpan untuk dicek: {tmp}")
    print(f"Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
