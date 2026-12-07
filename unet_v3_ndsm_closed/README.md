# U-Net v3: RGB + nDSM (CLOSED, kept for anyone who wants to try)

Same U-Net and training recipe as the active pipeline, but with a 4th input channel: **nDSM** (height above ground,
metres). Early fusion: the nDSM is added as an extra band of the first convolution. This track was closed; the
reasons are below and in the main README (section 11.2). The scripts work and are kept as they were.

## Why it was closed

- **Too many uncertain variables at once.** The labels were still OBIA when v3 was trained, so differences between
  RGB-only and RGB+nDSM could not be attributed to the nDSM.
- **nDSM quality uncertain.** The training DSM was photogrammetric and the DTM of unknown origin; ~7% of labeled
  pixels in the test area had nDSM < 1.5 m. In the target district it was unclear which rasters were LiDAR or
  photogrammetric. **Training and inference nDSM must come from the same kind of source.**
- **Small contribution.** Validation IoU at epoch 50 was only slightly higher (effb1: 0.832 / 0.245 / 0.322 vs
  0.821 / 0.237 / 0.316 RGB-only; srx50: 0.841 / 0.257 / 0.342 vs 0.824 / 0.248 / 0.326). The v3 model run with
  nDSM set to 0 was not far behind, and with vs without nDSM made no visible difference on rice-field false positives.

Worth reopening when labels are clean (as they are now) **and** a trustworthy nDSM of the same source exists for
both the training area and the target area.

## Files

| File | Purpose |
|---|---|
| `buat_dataset_unet_v3.py` | copy of `buat_dataset_unet_v2.py` + nDSM tiles (`<split>/ndsm/`, float32 metres, not normalized). Same seed and inputs give exactly the same tiles as v2, so the comparison is fair |
| `train_unet_bangunan_v3.py` | U-Net with `in_channels = 4`; loss, presets and edge weighting imported from `train_unet_bangunan_v2_1.py`. nDSM normalized as clip 0..`--ndsm-max` (default 40 m) / `--ndsm-max`, stored in the checkpoint |
| `prediksi_unet_v3_full.py` | inference (ensemble + TTA) with nDSM, then the same v2_3 post-processing; `--ndsm-nol` (test only: nDSM = 0), `--area` + `--split` |

These scripts **import modules from `../unet_training/`**. Either copy the three files into `unet_training/`, or
run them from this folder with:

```bat
set PYTHONPATH=..\unet_training
```

## How to run

**1. nDSM** in QGIS Raster Calculator (proven tool, transparent formula), negative values set to 0, using the
ortho's extent and resolution (*Use Selected Layer Extent* on the ortho) so the grid matches exactly:

```
("dsm@1" - "dtm@1") * (("dsm@1" - "dtm@1") > 0)
```

If the nDSM grid differs from the ortho, the scripts resample it bilinearly to the ortho's 0.1 m grid. Nodata and
pixels outside the split areas become 0. Check: roads ≈ 0 m, roofs ≈ 3–8 m; a constant offset of ±1 m on roads
means DSM and DTM use different vertical datums.

**2. Dataset** (`--border-px 3 --contact-px 5` are required; the defaults 2/3 are an old setting):

```bat
python buat_dataset_unet_v3.py --ortho "<ortho>.tif" --ndsm "<ndsm>.tif" ^
  --building "<labels>\bangunan_bersih_final.gpkg" --area "<labels>\area_split.gpkg" ^
  --border-px 3 --contact-px 5 --out "<work>\dataset_v3w"
```

The report lists nDSM nodata per split and the median nDSM inside labels.

**3. Training** (same settings as the active pipeline, see main README 6.3):

```bat
python -X faulthandler train_unet_bangunan_v3.py --data "<work>\dataset_v3w" ^
  --preset stage1-effb1 --lr 3e-4 --channel-weights 1 1 1 --batch 4 --accum 1 --epochs 300 ^
  --out "<work>\training\unet_v3_effb1"
```

The first log line prints the dataset's border/contact width; it must say 3 px / 5 px.

**4. Inference + polygons:**

```bat
python prediksi_unet_v3_full.py --ortho "<ortho>.tif" --ndsm "<ndsm>.tif" ^
  --model "<work>\training\unet_v3_effb1\best.pth" --tta ^
  --area "<labels>\area_split.gpkg" --split test --out "<results>\v3_effb1_test.gpkg"
```

- `--split` keeps only the area polygons with that split value and saves them as `<out>_area.gpkg`, which can be
  passed as `--area` to `../unet_training/prediksi_unet_v2_3_full.py` to compare v2 and v3 on exactly the same area.
- `--ndsm-nol` replaces the nDSM with 0 everywhere. **Test only** (to see how much the model relies on nDSM); the
  model was never trained without nDSM.
- Holes in LiDAR (glass roofs, water, flight-line gaps): fill with GDAL *Fill nodata* before inference.
- Not included: `cek_ndsm_jatinangor*.py` (custom DTM/nDSM checks that were abandoned in favour of the Raster
  Calculator formula above).
