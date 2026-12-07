#!/usr/bin/env python3
"""
potong_footprint_cakupan_las.py  —  keep only footprints that lie inside the LiDAR coverage (with a margin),
before the final 3dfier run.

Why: footprints outside the point-cloud coverage get height -99.99 in 3dfier, and footprints closer than the
3dfier search radius (building_radius_vertex_elevation, 3 m) to the coverage edge only get part of their points.
The LAS header extent is NOT enough: real coverage follows the flight lines (often a rotated rectangle).

Two modes (choose one):
  --cityjson  result of a FIRST 3dfier run with all footprints (method A, seconds):
              buildings with min-height-surface < -90 = outside coverage; buildings closer than --jarak to
              one of them = coverage edge; the rest is kept.
              Weakness: edges are detected through neighbouring buildings. If a road or empty land wider than
              --jarak lies at the coverage edge, buildings behind it are not detected as edge. Check in QGIS.
  --boundary  JSON from  pdal info --boundary <file.las> > boundary.json  (method B, most accurate, ~10 min
              for 27 GB): the hexbin boundary is shrunk by --jarak and footprints fully inside are kept.
              Check the boundary shape in QGIS first (e.g. QuickWKT plugin).

Examples:
  python potong_footprint_cakupan_las.py --footprint "<hasil>\\kecamatan_siku.gpkg" ^
    --cityjson "<lod12>\\output_cityjson\\kecamatan_lod1.json" --out "<lod12>\\footprint_dalam_las.gpkg"
  python potong_footprint_cakupan_las.py --footprint "<hasil>\\kecamatan_siku.gpkg" ^
    --boundary "<lod12>\\boundary_las.json" --out "<lod12>\\footprint_dalam_las.gpkg"

Dependencies: numpy, shapely >= 2, pyogrio
"""
import argparse
import json
import os
import sys

import numpy as np
import shapely
from pyogrio import raw


def ids_tanpa_titik(cityjson_path):
    with open(cityjson_path, encoding="utf-8") as f:
        cj = json.load(f)
    out = set()
    for o in cj["CityObjects"].values():
        if o.get("type") != "Building":
            continue
        at = o.get("attributes", {})
        if "min-height-surface" in at and float(at["min-height-surface"]) < -90:
            out.add(str(at.get("id")))
    return out


def main():
    ap = argparse.ArgumentParser(description="keep footprints inside LiDAR coverage")
    ap.add_argument("--footprint", required=True, help="footprint gpkg used as 3dfier input")
    ap.add_argument("--out", required=True, help="new gpkg")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cityjson", help="CityJSON from a first 3dfier run (method A)")
    g.add_argument("--boundary", help="pdal info --boundary JSON (method B)")
    ap.add_argument("--id-field", default="id", help="field used as uniqueid in the 3dfier config (default id)")
    ap.add_argument("--jarak", type=float, default=3.0, help="margin in m (default 3 = building_radius_vertex_elevation)")
    a = ap.parse_args()

    if os.path.exists(a.out):
        sys.exit(f"{a.out} already exists; choose another name.")
    m, fids, wkb, data = raw.read(a.footprint, return_fids=True)
    geom = shapely.from_wkb(wkb)
    fields = list(m["fields"])

    if a.cityjson:
        if a.id_field not in fields:
            sys.exit(f"Field '{a.id_field}' not in {a.footprint}. Fields: {fields}")
        ids = data[fields.index(a.id_field)].astype(str)
        kosong = np.isin(ids, list(ids_tanpa_titik(a.cityjson)))
        dekat = np.zeros(len(geom), dtype=bool)
        if kosong.any():
            tree = shapely.STRtree(geom[kosong])
            dekat[tree.query(geom, predicate="dwithin", distance=a.jarak)[0]] = True
        sel = ~kosong & ~dekat
        print(f"no points: {int(kosong.sum())} | edge (< {a.jarak} m): {int((dekat & ~kosong).sum())} | kept: {int(sel.sum())}")
    else:
        with open(a.boundary, encoding="utf-8") as f:
            b = json.load(f)
        wkt = b["boundary"]["boundary"]
        inside = shapely.buffer(shapely.from_wkt(wkt), -a.jarak)
        sel = shapely.within(geom, inside)
        print(f"kept: {int(sel.sum())} | dropped: {int((~sel).sum())}")

    raw.write(a.out, np.array(wkb, dtype=object)[sel], [c[sel] for c in data], fields,
              crs=m["crs"], geometry_type="Polygon", driver="GPKG")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
