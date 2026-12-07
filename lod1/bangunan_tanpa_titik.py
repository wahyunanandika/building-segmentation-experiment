#!/usr/bin/env python3
"""
bangunan_tanpa_titik.py  —  write the footprints that got no LiDAR points (height -99.99 in 3dfier) to a gpkg,
to inspect the real LiDAR coverage in QGIS (it usually shows as a rotated rectangle along the flight lines).

Example:
  python bangunan_tanpa_titik.py --footprint "<hasil>\\kecamatan_siku.gpkg" ^
    --cityjson "<lod12>\\output_cityjson\\kecamatan_lod1.json" --out "<lod12>\\bangunan_tanpa_titik.gpkg"
"""
import argparse
import os
import sys

import numpy as np
from pyogrio import raw

from potong_footprint_cakupan_las import ids_tanpa_titik


def main():
    ap = argparse.ArgumentParser(description="footprints without LiDAR points")
    ap.add_argument("--footprint", required=True)
    ap.add_argument("--cityjson", required=True, help="CityJSON from a 3dfier run with all footprints")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id-field", default="id")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} already exists; choose another name.")
    m, fids, wkb, data = raw.read(a.footprint, return_fids=True)
    fields = list(m["fields"])
    if a.id_field not in fields:
        sys.exit(f"Field '{a.id_field}' not in {a.footprint}. Fields: {fields}")
    ids = data[fields.index(a.id_field)].astype(str)
    sel = np.isin(ids, list(ids_tanpa_titik(a.cityjson)))
    raw.write(a.out, np.array(wkb, dtype=object)[sel], [c[sel] for c in data], fields,
              crs=m["crs"], geometry_type="Polygon", driver="GPKG")
    print("written:", int(sel.sum()), "->", a.out)


if __name__ == "__main__":
    main()
