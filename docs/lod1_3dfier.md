# LoD1 3D buildings from footprints + LiDAR (3dfier)

Turns the regularized footprints (`*_siku.gpkg`) into LoD1.2 blocks (one flat height per footprint) in CityGML and
CityJSON. Tested on one district: 46,428 footprints, LAS 1.4 of 27 GB (762 M points, **unclassified**), 42,295
buildings modelled, ~14 min per run.

## Why 3dfier

| Tool | Requirement | Outcome here | Decision |
|---|---|---|---|
| ArcGIS Pro (LAS Building Multipatch) | ground (2) and building (6) classes, 3D Analyst | not run; gives TIN roofs, LoD1 needs ~7 tools | not used |
| roofer v1.0.0 (3DBAG) | classes 2 and 6; CityJSONSeq output | failed: coordinates stored as float32 after offset → 219 polygons became invalid and one invalid polygon failed the whole tile | not used |
| **3dfier** (TU Delft) | footprints + LAS; empty `use_LAS_classes` = all points used; double coordinates | worked (second run, after clipping footprints to the coverage) | **used** |

How 3dfier lifts a building (read from its source): points inside the footprint **plus** points within
`building_radius_vertex_elevation` (3 m) of every footprint corner; last returns only; base = 10th percentile,
roof = 90th percentile. Without classification it still works because ground points around the corners fill the
low percentile and roof points the high one. Buildings without points get -9999 cm (min-height-surface = -99.99).

LoD levels (Biljecki et al. 2016): LoD1.2 = one block per building, one height. LoD1.3 = same footprint, several
blocks with different heights; 3dfier cannot make it (roofer can).

## Tools (Windows, no WSL/conda)

- 3dfier Windows build from the GitHub Releases page (unzip, `3dfier.exe`).
- PDAL (ships with QGIS; run from OSGeo4W Shell) to inspect the LAS.
- Python: `pip install pyogrio cjio shapely`.
- QGIS + plugin **CityJSON Loader** to view the result.

## Steps

1. **Footprints valid, same CRS as the LAS.** QGIS: Select by Expression `NOT is_valid($geometry)` → must be 0.
   Footprints do not need snapping for 3dfier.
2. **LAS header** (instant): `pdal info --metadata "<lidar>\file.las"`. Note extent, EPSG, point count, vertical datum
   (it may be empty). The header extent is only a bounding box, not the real coverage.
3. *(optional)* classes and returns (reads the whole file):
   `pdal info --stats --dimensions Classification "<file.las>"`. Classes all 0 = unclassified; fine for 3dfier.
4. **Config:** copy `lod1/config_lod1.example.yml`, set the footprint and LAS paths.
5. **Run 1 with all footprints** (temporary output):
   ```bat
   3dfier.exe "<lod12>\config_lod1.yml" --CityGML "<lod12>\output_gml\kecamatan_lod1.gml" ^
     --CityJSON "<lod12>\output_cityjson\kecamatan_lod1.json"
   ```
   Buildings outside the coverage get -99.99 and make the whole model look flat or sunken in viewers.
6. **Clip footprints to the coverage** (keep a 3 m margin). Footprints are selected whole, never cut.
   ```bat
   :: method B (recommended, used for the later districts; one or more LAS files)
   :: real coverage per LAS (OSGeo4W Shell, reads all points, ~10 min per 27 GB) - see lod1\pdal_boundary_example.bat
   pdal info --boundary "<lidar>\block_1.las" > "<lod12>\b_1.json"
   pdal info --boundary "<lidar>\block_2.las" > "<lod12>\b_2.json"
   python lod1\potong_footprint_multi_las.py --footprint "<hasil>\kecamatan_siku.gpkg" ^
     --boundary "<lod12>\b_1.json" "<lod12>\b_2.json" --out-dir "<lod12>"
   ```
   Output in `--out-dir`: `footprint_dalam_las.gpkg` (3dfier input), `footprint_luar_las.gpkg` (excluded, check in QGIS),
   `cakupan_gabungan.gpkg` (union of coverages after the inward buffer). Options: `--buffer 3.0` (m, equals
   `building_radius_vertex_elevation`), `--ambang 1.0` (minimum fraction of the footprint inside the coverage).
   ```bat
   :: method A (seconds, quick check), from the result of run 1
   python lod1\potong_footprint_cakupan_las.py --footprint "<hasil>\kecamatan_siku.gpkg" ^
     --cityjson "<lod12>\output_cityjson\kecamatan_lod1.json" --out "<lod12>\footprint_dalam_las.gpkg"
   ```
   Method A detects the edge through neighbouring buildings; a road or empty strip wider than 3 m at the edge hides it.
   To look at the excluded buildings: `python lod1\bangunan_tanpa_titik.py ...` (same arguments as method A).
   Method C (manual, ~2 min): draw the coverage in QGIS, Buffer −3 m, Select by Location "are within".
7. **Run 2:** change `datasets` under `input_polygons` to `footprint_dalam_las.gpkg` and run 3dfier again.
8. **Check heights from geometry:** `python lod1\cek_tinggi_cityjson.py --cityjson "<...>\kecamatan_lod1.json"`
   → no -99.99, plausible median.
9. **Fix CityJSON** (3dfier writes version 1.0 with numeric `lod` and CRS label EPSG:7415):
   ```bat
   cjio "<...>\kecamatan_lod1.json" upgrade crs_assign 32748 save "<...>\kecamatan_lod1_v20.city.json"
   ```
   Use your EPSG code. Do not add `validate` in the same command unless `cjvalpy` is installed (cjio aborts and
   saves nothing); validate separately or on validator.cityjson.org.
10. **Fix the CityGML CRS label** (PowerShell, original untouched):
    ```powershell
    $f = "<...>\kecamatan_lod1.gml"
    (Get-Content $f -Raw).Replace("urn:ogc:def:crs:EPSG::7415", "urn:ogc:def:crs:EPSG::32748") |
      Set-Content ($f -replace "\.gml$", "_32748.gml") -Encoding UTF8
    ```
11. **View in QGIS 3D:** Vector → CityJSON Loader → load the `_v20.city.json`.
    - Terrain: flat with offset = median base height (quick), or a DEM interpolated (TIN) from a field
      `z_dasar = z_min($geometry)` on building centroids (buildings always touch the ground).
    - Sharp ortho: 3D View → Configure → Advanced: map tile resolution 2048–4096, max screen error 1–2 px.
    - Building style: no edges, Realistic (Phong), **Altitude clamping: Absolute** (heights are already absolute).
    - "has invalid geometry" warnings when making centroids are expected (vertical walls are zero-area in 2D).

## Problems seen

| Problem | Cause | Fix |
|---|---|---|
| Model looks flat / some blocks sink | footprints outside coverage get -99.99 | step 6, then run 2 |
| QGIS CityJSON Loader: `TypeError: index 0 has type 'int'` | CityJSON v1.0 numeric `lod` | `cjio ... upgrade` |
| Wrong CRS label (EPSG:7415) | hard-coded in 3dfier | `cjio crs_assign`, text replace in GML |
| `ERROR: The supplied extent is not valid` | placeholder `extent` left in config | remove or fill `extent` |
| roofer writes 0 buildings ("feature that is not valid") | float32 coordinates in roofer v1.0.0 | use 3dfier; for roofer snap to 1 cm first |
