#!/usr/bin/env python3
"""
cek_tinggi_cityjson.py  —  check building heights from the GEOMETRY of a CityJSON file (not from a viewer).

Computes z_max - z_min per building and handles CityJSON with or without "transform".
Some viewers render all faces flat cyan, so correct 3D blocks can look flat; check the numbers instead.
Expected after the final 3dfier run: no -99.99 values, plausible median (one district: median 4.79 m, max 38.6 m).

Example:
  python cek_tinggi_cityjson.py --cityjson "<lod12>\\output_cityjson\\kecamatan_lod1.json"
"""
import argparse
import json

import numpy as np


def kumpul(b, out):
    if isinstance(b, int):
        out.append(b)
    else:
        for x in b:
            kumpul(x, out)


def main():
    ap = argparse.ArgumentParser(description="building heights from CityJSON geometry")
    ap.add_argument("--cityjson", required=True)
    ap.add_argument("--rendah", type=float, default=0.5, help="report buildings lower than this (m)")
    a = ap.parse_args()

    with open(a.cityjson, encoding="utf-8") as f:
        cj = json.load(f)
    V = np.array(cj["vertices"], dtype=float)
    if "transform" in cj:
        V = V * np.array(cj["transform"]["scale"]) + np.array(cj["transform"]["translate"])
    tg, minh = [], []
    for o in cj["CityObjects"].values():
        if o.get("type") != "Building":
            continue
        at = o.get("attributes", {})
        if "min-height-surface" in at:
            minh.append(float(at["min-height-surface"]))
        for g in o.get("geometry", []):
            idx = []
            kumpul(g["boundaries"], idx)
            z = V[idx, 2]
            tg.append(z.max() - z.min())
    tg = np.array(tg)
    print("buildings (geometries):", len(tg))
    if len(tg):
        print("geometry height: median %.2f m, min %.2f, max %.2f" % (np.median(tg), tg.min(), tg.max()))
        print(f"geometry height < {a.rendah} m:", int((tg < a.rendah).sum()))
    print("lowest vertex z: %.2f" % V[:, 2].min())
    if minh:
        print("buildings with min-height-surface < -90 (no points):", int((np.array(minh) < -90).sum()))


if __name__ == "__main__":
    main()
