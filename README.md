# Building footprint segmentation from drone orthophotos (U-Net, 3 channels)

Pipeline that turns an RGB drone orthophoto (Indonesia, ~5–10 cm GSD) into **one polygon per building**, including
houses that share walls, and optionally into right-angled polygons and LoD1 3D blocks.

- **Model:** U-Net (segmentation_models.pytorch) predicting three channels: `body`, `border`, `contact`.
  Recipe based on the 1st-place solution of the Open Cities AI Challenge, plus edge weighting from Google Open Buildings.
- **Key lesson:** label quality mattered more than the model. Retraining the same U-Net on labels re-digitized
  at pixel level raised validation IoU from 0.82 / 0.24 / 0.32 to **0.92 / 0.46 / 0.44** (body / border / contact).
- **Training data is not included** in this repository (see [Data](#3-data-not-included)).

Code comments and log messages are in Indonesian; this README and `docs/` are in English.

![pipeline](docs/images/pipeline.png)

---

## Contents

1. [Status and results](#1-status-and-results)
2. [Why this approach](#2-why-this-approach)
3. [Data (not included)](#3-data-not-included)
4. [Environment](#4-environment)
5. [Repository layout](#5-repository-layout)
6. [Step-by-step: from labels to polygons](#6-step-by-step-from-labels-to-polygons)
7. [Judging results](#7-judging-results)
8. [Known issues](#8-known-issues)
9. [Troubleshooting](#9-troubleshooting)
10. [How to continue this work](#10-how-to-continue-this-work)
11. [Discontinued approaches](#11-discontinued-approaches)
12. [References](#12-references)
13. [License](#13-license)

---

## 1. Status and results

| Item | State (December 2026) |
|---|---|
| Model in use | U-Net v2.1, EfficientNet-B1 encoder, trained on 7 re-digitized areas (6 train, 1 valid), `best.pth` |
| Validation IoU | body 0.917 / border 0.459 / contact 0.444 (epoch 200) |
| Post-processing | `v2_3`: watershed on the predicted line map, one region per house, no holes |
| Regularization | `regularisasi_ruas.py`: right angles per wall segment, shared walls stay a single line |
| 3D | LoD1.2 with 3dfier from footprints + unclassified LiDAR (done for one district, see [docs/lod1_3dfier.md](docs/lod1_3dfier.md)) |
| Open problem | rice fields (*sawah*) and sports fields sometimes segmented as buildings; handled by adding negative areas (6.1) |
| Final acceptance | **visual review by the digitization team**, not a metric |

![IoU per run](docs/images/iou_per_run.png)

The grey bars (old model, OBIA labels) were measured against different labels on a different validation area, so
they are only a rough reference. All other bars use the same validation area and labels.

| Run | Train data | body | border | contact | Note |
|---|---|---|---|---|---|
| old v21w | OBIA labels | 0.821 | 0.237 | 0.316 | not comparable (different labels/area) |
| E28, 50 epochs | 3 clean areas | 0.661 | 0.156 | 0.271 | too few training steps |
| E29, 300 epochs | 3 clean areas | 0.873 | 0.386 | 0.413 | plateau from ~epoch 150 |
| E32, 200 epochs | 6 clean areas | **0.917** | **0.459** | **0.444** | current model |

Full history of every experiment (E1–E32), including failures: [docs/experiment_history.md](docs/experiment_history.md).

---

## 2. Why this approach

**Why U-Net with three channels.** A binary building mask merges a row of attached houses into one blob. Predicting
`border` (a ring inside each building) and `contact` (lines where two buildings touch) lets post-processing split
them (SpaceNet / TernausNetV2 pattern). Loss is `2×BCE + Dice` per channel with Gaussian edge weighting; Dice alone
made the thin `contact` channel collapse.

**Why the labels were re-digitized.** The first training labels came from OBIA and were digitized at land-use map
scale, so edges did not sit on the roof edges. A per-pixel loss then punishes the model when it is right.
Literature agrees: map-derived labels contain omission and registration noise (Mnih & Hinton 2012); boundary noise
is the hardest to detect and training on the cleanest 50% of patches beat a random 50% (F1 80.34 vs 75.25,
label-noise benchmark 2026); dense supervision reproduces label inconsistencies (iSAGE 2026). Even a 1:1000 map is
several 10 cm pixels off, so labels are digitized zoomed in until pixels are visible.

**Why not SAM3.** See [11.1](#111-sam3--lora-fine-tuning). In short: fine-tuning SAM3 with LoRA made it worse,
while the U-Net trained on the *same noisy* labels was already much better, and it improved further with clean labels.

**Why not nDSM.** See [11.2](#112-u-net-v3-rgb--ndsm). Too many uncertain variables, and no measurable benefit.

---

## 3. Data (not included)

The repository contains code only. To train you need:

| Input | Format | Notes |
|---|---|---|
| Orthophoto | GeoTIFF RGB (or RGBA), projected CRS in metres | Read and resampled to **0.1 m/px**. Training area: 10 cm GSD |
| Building labels | SHP or GPKG polygons, same area as the ortho | Digitized per pixel, see [docs/labeling_guide.md](docs/labeling_guide.md) |
| Split areas | GPKG polygons with a text field `split` = `train` / `valid` (optional `test`) | Tiles are only cut inside these polygons; pixels outside are set to 0 |

Labeling rules in one line each (details in the guide):

- One building = one polygon; attached units are separate polygons (a 4-unit shophouse = 4 polygons).
- Digitize the visible roof edge at pixel level (zoom 1:10 up to 1000:1), but keep the building's shape: straight
  walls, vertices only at real corners, no pixel staircase.
- Trees: if a tree covers a small part of the roof, digitize the full building; if it covers about half of the roof
  or more, digitize only the visible part (otherwise the model learns that canopy is building).
- Inside a split area, **every** building must be labeled. Unlabeled areas (rice fields, fields) teach the model "not a building".
- Keep the validation area fixed while adding training areas, so runs stay comparable.

---

## 4. Environment

Tested on Windows 11, RTX 4060 Ti 16 GB, **global Python 3.11.9** (no conda/venv/WSL), torch 2.9.1 + CUDA 12.8.

```bat
:: PyTorch with CUDA 12.8 (once)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

:: everything else
python -m pip install -r requirements.txt
```

`shapely >= 2.2` (GEOS >= 3.14) is required for `coverage_clean`. Check with
`python -c "import shapely; print(shapely.__version__, shapely.geos_version)"`.

**PROJ on this machine type:** if a PostGIS installation set `PROJ_LIB` to an old `proj.db`, CRS such as
EPSG:23834 are read as `LOCAL_CS` / "Unknown CRS". In every new Command Prompt run:

```bat
set PROJ_LIB=
set PROJ_DATA=
```

---

## 5. Repository layout

```
README.md
requirements.txt
THIRD_PARTY.md
docs/
  experiment_history.md     E1–E32: what was tried, evidence, status
  labeling_guide.md         how to digitize training labels
  lod1_3dfier.md            footprints + LiDAR -> LoD1 (3dfier), step by step
  images/
unet_training/              ACTIVE pipeline (run from this folder)
  rapikan_label_v1.py         clean labels (overlap, self-intersection) + report
  buat_dataset_unet_v2.py     tiles + 3-band masks (body/border/contact)
  train_unet_bangunan_v2_1.py training (2×BCE + Dice + edge weighting)
  prediksi_unet_v2_3_full.py  one command: inference (ensemble + TTA) -> prob -> polygons (v2_3)
  prediksi_unet_v2_3.py       post-processing only, from an existing *_prob.tif (fallback, keep it)
  prediksi_unet_v2_3_resume.py same post-processing, crash-safe and resumable, for very large areas
  rapikan_coverage.py         optional: clean + simplify as a coverage (no right angles)
  regularisasi_ruas.py        right-angle regularization per wall segment
  regularisasi_ruas_v2.py     runs regularisasi_ruas.py per block for >~46k buildings
  buat_dataset_unet.py, train_unet_bangunan_v2.py, prediksi_unet.py, prediksi_unet_v2.py,
  unet_common.py, transforms_bangunan.py
                              modules imported by the scripts above (do not delete)
unet_v3_ndsm_closed/        U-Net RGB + nDSM (closed track, working scripts kept for reuse)
lod1/                       LoD1 helpers (see docs/lod1_3dfier.md)
  config_lod1.example.yml     3dfier config without point-cloud classification
  pdal_boundary_example.bat   real LiDAR coverage per LAS (pdal info --boundary)
  potong_footprint_multi_las.py keep footprints inside the union of one or more LAS coverages (recommended)
  potong_footprint_cakupan_las.py same, from the result of a first 3dfier run (quick check)
  bangunan_tanpa_titik.py     footprints that got no LiDAR points
  cek_tinggi_cityjson.py      building heights from CityJSON geometry
sam3_lora_discontinued/     SAM3 + LoRA fine-tuning (discontinued, kept for reference)
```

All scripts are standalone `.py` files run with regular Python (not the QGIS Python console). Every runnable script
has `--help` and a docstring with an example (except the SAM3 trainer, which follows the SAM3_LoRA workflow).

---

## 6. Step-by-step: from labels to polygons

Run everything from `unet_training\` in Command Prompt. Use a **new output name every run**; most scripts refuse
to overwrite.

### 6.1 Clean the labels — `rapikan_label_v1.py`

```bat
python rapikan_label_v1.py --in "<labels>\bangunan.shp" --out "<labels>\bangunan_bersih.gpkg"
```

| What it does | How |
|---|---|
| self-intersection / multipart | `make_valid`, keep the largest part; lost area recorded in `lap_invalid` |
| overlap between neighbours | `shapely.coverage_clean(merge_strategy="longest_border")`: the overlap goes to the polygon sharing the longest border (same rule as GRASS `v.clean rmarea`) |
| large overlap (≥ 10% of the smaller polygon) | **not touched**, flagged `overlap_besar` (likely duplicate or digitizing error) |
| gaps | **never closed** (real gaps exist); gaps < 10 cm touching ≥ 2 buildings are reported in `lap_gap` |
| shape | no simplification |

Thresholds: `--noise 0.10` (m, overlap width counted as "small"; 1 training pixel), `--overlap-flag 0.10`,
`--gap-report 0.10` (m; gaps 10–50 cm are treated as real, matching the 5 px contact channel), `--change-flag 0.20`.

Output GPKG layers: `bangunan` (original attributes + `qc_id` + `qc_flag`), `lap_invalid`, `lap_overlap`, `lap_gap`,
`lap_berubah_besar`, plus `<out>_laporan.txt`.

**Check `<out>_laporan.txt`:**

- `coverage valid ... (tanpa bangunan overlap_besar)` must be `True`.
- If `overlap besar` > 0: open `lap_overlap` in QGIS, filter `kategori = 'besar'`, fix those in the **source** SHP, rerun with `--overwrite`.
- Rows in `lap_invalid` with a large `luas_hilang` (bow-tie polygons lose half their area): fix manually.

![clean labels test](docs/images/clean_labels_test.png)

**Then export only the `bangunan` layer** to its own file, because `buat_dataset_unet_v2.py` has no `--layer`
option and reads the first layer:

```bat
:: QGIS: right-click layer "bangunan" > Export > Save Features As..., or in OSGeo4W Shell:
ogr2ogr -f GPKG "<labels>\bangunan_bersih_final.gpkg" "<labels>\bangunan_bersih.gpkg" bangunan
```

### 6.2 Build the dataset — `buat_dataset_unet_v2.py`

```bat
python buat_dataset_unet_v2.py --ortho "<ortho>.tif" ^
  --building "<labels>\bangunan_bersih_final.gpkg" ^
  --area "<labels>\area_split.gpkg" --border-px 3 --contact-px 5 ^
  --out "<work>\dataset_v2w"
```

- `--border-px 3 --contact-px 5` are **required** (defaults 2/3 are an older setting; thinner lines cap the IoU of border/contact).
- Tiles: 1024 × 1024 px at 0.1 m (102.4 m), cut only inside the split areas. Empty tiles are kept up to `--max-empty`
  (default 0.3 = at most 30% of tiles). If you added negative areas (rice fields), raise it to 0.5 and check the log
  line `[train] ... (X kosong dari Y)`: if X is much smaller than Y, negative tiles are being dropped.
- Check `<out>\preview\train` and `\valid`: yellow edges must sit on the roof edges, red = contact lines.
- The log prints the train tile count and `±N iterasi/epoch pada batch 6`. Keep this number; you need it in 6.3.

### 6.3 Train — `train_unet_bangunan_v2_1.py`

```bat
python -X faulthandler train_unet_bangunan_v2_1.py --data "<work>\dataset_v2w" ^
  --preset stage1-effb1 --lr 3e-4 --channel-weights 1 1 1 --batch 4 --accum 1 --epochs 300 ^
  --out "<work>\training\unet_effb1_<name>"

:: second model for the ensemble
python -X faulthandler train_unet_bangunan_v2_1.py --data "<work>\dataset_v2w" ^
  --preset stage3-srx50 --lr 3e-4 --channel-weights 1 1 1 --batch 4 --accum 1 --epochs 200 ^
  --out "<work>\training\unet_srx50_<name>"
```

| Parameter | Value | Why |
|---|---|---|
| `--batch 4 --accum 1` | | The optimizer steps only every `--accum` iterations and the loader uses `drop_last=True`. With the defaults (batch 6, accum 4) and fewer than 24 train tiles, **the weights are never updated** (E27). `--batch` must be ≤ number of train tiles. |
| `--epochs 200–300` | | With a small dataset one epoch is only a few steps, and PolyLR decays the learning rate to 0 at the last epoch. 50 epochs gave body 0.66; 300 gave 0.87 on the same data. Plateau around epoch 150. |
| `--lr 3e-4`, `--channel-weights 1 1 1` | | v2w recipe (equal weight for the line channels). |
| no `--init` | | Start from ImageNet. Initializing from the old model would inherit the systematic OBIA errors. |
| `-X faulthandler` | | Prints a stack trace if Python dies in native code (see Troubleshooting). |

**Read the log:**

- `[data] train N tile, valid M tile, K iterasi/epoch`: K must be ≥ 1, and ≥ `--accum`.
- Epoch 1 IoU body should rise within the first epochs. Flat IoU around 0.08 = no weight updates (see `--accum`).
- Expected on the current data: body ~0.9, border ~0.45, contact ~0.44.
- Val loss is not comparable between different datasets; compare IoU on the same valid area.

**Which checkpoint:** `best.pth` (lowest val loss). In E29 val loss rose at the end while train loss kept falling
(mild overfit) and the final IoU was not better than the peak. Compare `best.pth` and `last.pth` visually if unsure.

Training time on the current data (RTX 4060 Ti): ~8 min for 300 epochs on 3 train areas, ~12 min for 200 epochs on 6 train areas.

### 6.4 Inference + polygons — `prediksi_unet_v2_3_full.py`

```bat
python prediksi_unet_v2_3_full.py --ortho "<ortho>.tif" ^
  --model "<work>\training\unet_effb1_<name>\best.pth" ^
  --model "<work>\training\unet_srx50_<name>\best.pth" --tta ^
  --out "<results>\<area>_raw.gpkg"
```

- Inference follows the Open Cities predictor: resample to 0.1 m, 1024 px windows with 256 px cut-edge, nodata
  windows skipped, TTA d4 (`--tta`), average of the models' sigmoids. Output `<out>_prob.tif` (3 bands, values 1–255).
- **The prob is reused automatically** if it was made from the same ortho + models + TTA (signature tag in the file),
  so rerunning with other post-processing options does not repeat inference. Force with `--force-infer`.
- `--area <polygons.gpkg>` limits inference and post-processing to the polygons. **All polygons in the file are
  merged**; the `split` field is ignored. To process only the test area, export those polygons first.
  `--split` does not exist in this script (only in the v3 script).
- The CRS is written as the ortho's EPSG code (`--epsg` to force).
- Do **not** feed an ortho finer than ~5 cm without resampling; the model was trained at 0.1 m with ±30% scale
  augmentation (E12). The script resamples automatically.

Time: ~25 min for 2.2 × 2.0 km, ~80–90 min for 3.7 × 3.5 km (ensemble of two models + TTA).

**How v2_3 turns prob into polygons** (OWT-UCM pattern):

1. area S = body > 0.5 or line > 0.3, holes filled;
2. line map E = max(border, contact);
3. cores = peaks of distance-to-line (h-maxima ≥ 0.2 m) where E < 0.2, one core per house body;
4. watershed on E: boundaries sit on the line peaks and are always closed;
5. merge regions whose shared boundary is weak (mean E < `--t-edge`, default 0.4);
6. region with ≥ 50% body (`--min-frac 0.5`) = building, filled; thin or small regions go to the nearest neighbour.

Options are passed through from `prediksi_unet_v2_3_full.py` to v2_3, e.g. `--t-edge 0.3 --fill-holes 200 --min-frac 0.3`.

| Option | Default | Meaning |
|---|---|---|
| `--t-body` | 0.5 | body threshold for the building area |
| `--t-line` | 0.3 | line pixels above this also count as building area |
| `--t-core` | 0.2 | cores are taken where the line map is below this |
| `--h-core` | 0.2 m | minimum distance difference for two peaks to become separate cores (house bodies) |
| `--w-dist` | 0.1 | weight of distance in the watershed relief (line = 1) |
| `--t-edge` | 0.4 | boundaries with mean line value below this are removed (regions merged). **Raise if houses are split, lower if attached houses merge** |
| `--min-frac` | 0.5 | minimum body fraction for a region to be a building |
| `--min-area` | 4.0 | minimum building area |
| `--fill-holes` | 25.0 | holes smaller than this are filled |
| `--min-edge-px`, `--min-width`, `--wall` | 1, 1.0, 1.0 | small-geometry rules (see code) |
| `--chunk`, `--margin` | 4096, 512 | processing in chunks of 4096 px with 512 px overlap |

| v2_3 on synthetic test (43 buildings) | v2_1 | v2_2 | v2_3 |
|---|---|---|---|
| normal prob | F1 0.952, 25 holes | F1 0.977, 0 holes | **F1 0.988, 0 holes** |
| broken lines + blobs | F1 0.592, 52 holes | F1 0.878 | **F1 0.988, 0 holes** |
| short false lines | F1 0.952 | F1 0.933 | **F1 0.966** |

![v2_3 comparison](docs/images/v2_3_comparison.png)

### 6.5 Post-processing only (fallback)

If `_prob.tif` exists and only the polygon step must be redone (different options, or the full script failed after inference):

```bat
python prediksi_unet_v2_3.py --prob "<results>\<area>_raw_prob.tif" --out "<results>\<area>_raw_v2.gpkg"

:: very large areas or crashes: same result, each chunk in its own process, resumable
python prediksi_unet_v2_3_resume.py --prob "<results>\<area>_raw_prob.tif" --out "<results>\<area>_raw_v2.gpkg"
```

If the resume script stops, run the **same** command again; finished chunks are skipped.

### 6.6 Regularization (right angles)

```bat
:: tested up to ~46k buildings in one go
python regularisasi_ruas.py --in "<results>\<area>_raw.gpkg" --out "<results>\<area>_siku.gpkg"

:: larger areas (GEOS crashed on 110k buildings): automatic blocks, crash-safe
python regularisasi_ruas_v2.py --in "<results>\<area>_raw.gpkg" --out "<results>\<area>_siku.gpkg"

:: optional: clean + simplify without forcing right angles
python rapikan_coverage.py --in "<results>\<area>_raw.gpkg" --out "<results>\<area>_rapi025.gpkg"
```

Why per wall segment: regularizing each building separately moves a shared wall twice, creating gaps and overlaps.
`regularisasi_ruas.py` cleans the coverage, removes thin slivers (< 0.6 m), aligns each building's main direction
with neighbours (< 10°), splits all boundaries into segments at wall junctions (each shared wall exists once),
straightens each segment, and rebuilds polygons. Isolated buildings use `buildingregulariser`.

| Parameter | Default | Meaning |
|---|---|---|
| `--simplify` | 0.3 m | simplification before straightening |
| `--max-dev` | 25° | segments more oblique than this are kept (truly oblique walls) |
| `--max-move` | 1.0 m | a new corner may move at most this far |
| `--min-seg` | 0.8 m | oblique segments shorter than this are forced to the main direction (sharp corners) |
| `--node-move` | 0.5 m | max move of a wall junction |
| `--neighbor-deg` | 10° | direction difference to align with neighbours |
| `--gap` | 0.15 m | gaps between houses closed during cleaning |
| `--min-area` | 1.0 | buildings smaller than this after cleaning are dropped |
| `--fin` | 0.3 m | slivers thinner than 2× this are moved or removed; 0 = off |
| `--no-45` | – | disable 45° angles |

`regularisasi_ruas_v2.py` runs `regularisasi_ruas.py` unchanged: data with ≤ `--max-blok` buildings (default 25,000)
runs in one go; larger data is split at the median along the longest side until each block fits, each block runs in
its own process, a crashing block is split again down to `--min-blok` (500) and copied raw if it still fails
(`reg_status = 'raw'`). An interrupted run resumes from the `<out>_blok` folder. All `regularisasi_ruas.py`
options can be added.

Field `reg_iou` (IoU vs the shape before regularization) helps pick buildings to check, e.g. `reg_iou < 0.85`.
`regularisasi_ruas_v2.py` prints how many shared walls cross block borders (those may not be perfectly closed).

![regularization A vs B](docs/images/regularization_A_vs_B.png)

### 6.7 LoD1 3D blocks

Footprints + LiDAR → CityGML/CityJSON with 3dfier, no point-cloud classification needed:
[docs/lod1_3dfier.md](docs/lod1_3dfier.md).

---

## 7. Judging results

- The digitization team judges results **visually**; F1/IoU numbers in this repo are for comparing setups, not accuracy claims.
- Compare models on the **same area** (same `--area` polygons), side by side in QGIS.
- Look at four things separately: boundary fit, attached houses split correctly, missed buildings, false positives
  (rice fields, sports fields, dark roads).
- The validation area is small and from the same ortho as training, so validation IoU is optimistic; a new district is the real test.

---

## 8. Known issues

| Issue | Cause | Handling |
|---|---|---|
| Rice fields / sports fields detected as buildings | almost absent from the first training areas | add areas containing them **without** labeling them (negatives); raise `--max-empty` |
| One building split in two (over-segmentation) | model draws a line at a roof material/colour change | raise `--t-edge`; else manual edit |
| Attached houses merged | no visible line between them | more training examples of attached houses; manual edit |
| Holes on dark metal roofs | low body probability, line present | `--fill-holes 200 --min-frac 0.3` (risk: courtyards filled) |
| Big polygons at ortho edge | white/nodata background not masked | mask nodata before inference (not implemented) |

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| IoU flat (~0.08), loss not falling, 0.0 min/epoch | iterations per epoch < `--accum`, optimizer never steps | `--batch 4 --accum 1`; batch ≤ train tiles |
| Training exits with no message | native crash (CUDA/driver) in `loss.backward()` | run with `python -X faulthandler`; restart the PC and rerun the same command (worked). If it repeats, try `--no-amp`, update the NVIDIA driver |
| `error: unrecognized arguments: --split test` | `--split` only exists in the v3 script (`unet_v3_ndsm_closed/`); in v2_3_full extra options are forwarded to v2_3 | export the test polygons and pass them with `--area` |
| Inference processes far more than expected | `--area` merges all polygons in the file | pass a file with only the wanted polygons |
| Dataset uses the wrong layer | GPKG with several layers; the dataset script reads the first | export the `bangunan` layer to its own file |
| "Unknown CRS", EPSG read as LOCAL_CS | `PROJ_LIB` points to an old proj.db | `set PROJ_LIB=` and `set PROJ_DATA=` |
| Script stops with access violation in shapely | shapely < 2.0.4 with numpy 2 | `pip install -U shapely` |
| `coverage_clean` missing | shapely < 2.2 | `pip install -U shapely` (needs GEOS 3.14) |
| Training refuses to start | `--out` already contains `best.pth` | use a new folder |
| `regularisasi_ruas.py` crashes on a very large area | GEOS on >~100k buildings | `regularisasi_ruas_v2.py` |

---

## 10. How to continue this work

1. **Add clean training areas in batches**, prioritizing variety (roof types, dense settlements, large buildings,
   roofs under trees, rice fields, sports fields) over area size. Retrain after each batch and check whether
   validation IoU and the visual result still improve.
2. **Digitize where the model fails:** run the latest model on undigitized areas, pick tiles with the most errors.
3. Model output can be used as a digitizing draft, but correct it as strictly as digitizing from scratch, otherwise
   model errors end up in the labels.
4. **Keep the validation area fixed.** If it must change (e.g. to include rice fields), do it once and treat that run as the new baseline.
5. Train SE-ResNeXt50 with the same settings and use the effb1 + srx50 ensemble.
6. Evaluate on a new district visually, then regularize and build LoD1.
7. Not done yet: nodata masking (6.4/8), hole rule "v2_4" (close a hole only if mean body inside ≥ 0.2), moving
   v2_3 + regularization into the QGIS plugin with parcel mode.

---

## 11. Discontinued approaches

### 11.1 SAM3 + LoRA fine-tuning

Code: [sam3_lora_discontinued/](sam3_lora_discontinued/) — see its README for how it was run.

**What was tried.** SAM3 with the text prompt "building" (via GeoOSAM / QGIS plugin), then LoRA fine-tuning of the
DETR decoder + mask decoder on the Jatinangor labels (Jatinangor only, and 50/50 mixed with the original data).

**Why it was discontinued.**

- Original SAM3: good per-pixel precision, but weak on roofs under trees and often merged attached roofs.
- Fine-tuned on Jatinangor only: worse than the original model; dark roads were detected as buildings and edge precision dropped.
- 50/50 mix: roofs under trees improved, but per-pixel precision was lost.
- A U-Net trained on **the same noisy OBIA labels** was judged much better than SAM3 by the user and the
  digitization team (attached houses split, roofs under trees captured, no dark roads). The U-Net is more robust to
  bad labels than the fine-tuned SAM3, and it improved further once labels were clean.
- Practical cost: SAM3 weights are ~3.4 GB per merged model, LoRA training needs a restricted scope to fit 16 GB VRAM,
  and SAM3 comes with its own license.

### 11.2 U-Net v3 (RGB + nDSM)

**What was tried.** The same U-Net with a 4th input channel: nDSM (DSM − DTM, metres). Validation IoU at epoch 50
was slightly higher than RGB-only (0.832 / 0.245 / 0.322 vs 0.821 / 0.237 / 0.316).

**Why it was closed.**

- Too many uncertain variables at once: labels were still OBIA, so differences could not be attributed to nDSM.
- nDSM quality uncertain: the training DSM was photogrammetric and the DTM of unknown origin (~7% of labeled
  pixels had nDSM < 1.5 m); in the target district it was unclear which rasters were LiDAR or photogrammetric,
  while training and inference nDSM must be of the same kind.
- Small contribution: the v3 model run with nDSM set to 0 was not far behind; with vs without nDSM made no visible
  difference on the rice-field false positives.

It may be worth reopening only when labels are clean and a trustworthy nDSM of the same source exists for both
training and target areas. The v3 scripts are kept in [unet_v3_ndsm_closed/](unet_v3_ndsm_closed/) with
instructions, for anyone who wants to try.

---

## 12. References

1. Ronneberger, Fischer, Brox (2015). U-Net. https://arxiv.org/abs/1505.04597
2. qubvel — Open Cities AI Challenge, 1st place solution. https://github.com/qubvel/open-cities-challenge
3. segmentation_models.pytorch. https://github.com/qubvel-org/segmentation_models.pytorch
4. Sirko et al. (2021). Continental-Scale Building Detection from High Resolution Satellite Imagery (Google Open Buildings; edge weighting). https://arxiv.org/abs/2107.12283
5. Iglovikov et al. (2018). TernausNetV2 (body / border / contact). https://arxiv.org/abs/1806.00844
6. Arbeláez, Maire, Fowlkes, Malik (2009/2011). From Contours to Regions; Contour Detection and Hierarchical Image Segmentation (OWT-UCM). https://vision.ics.uci.edu/papers/ArbelaezMFM_CVPR_2009
7. Girard et al. (2021). Polygonal Building Extraction by Frame Field Learning. https://arxiv.org/abs/2004.14875
8. Mnih, Hinton (2012). Learning to Label Aerial Images from Noisy Data. ICML. https://icml.cc/imls/conferences/2012/papers/318.pdf
9. Fobi et al. (2020). Learning to segment from misaligned and partial labels. https://arxiv.org/abs/2005.13180
10. Data-Centric Benchmark for Label Noise Estimation and Ranking in Remote Sensing Binary Building Segmentation (2026). Neurocomputing 705. https://arxiv.org/abs/2603.00604
11. iSAGE (2026). Human-in-the-loop RS segmentation via sparse point supervision. https://arxiv.org/abs/2606.10136
12. Neupane, Aryal, Rajabifard (2025). Fine-Tuning-Based Transfer Learning for Building Extraction from Off-Nadir Images. Remote Sens. 17, 1251. https://doi.org/10.3390/rs17071251
13. Shapely `coverage_clean`. https://shapely.readthedocs.io/en/stable/reference/shapely.coverage_clean.html
14. GRASS GIS `v.clean` (rmarea). https://manpages.debian.org/testing/grass-doc/v.clean.1grass.en.html
15. Ledoux et al. (2021). 3dfier: automatic reconstruction of 3D city models. JOSS 6(57), 2866. https://github.com/tudelft3d/3dfier
16. Biljecki, Ledoux, Stoter (2016). An improved LOD specification for 3D building models. CEUS. https://3d.bk.tudelft.nl/hledoux/pdfs/16_ceus_lod_specs.pdf
17. Weir et al. (2019). SpaceNet MVOI (SpaceNet 4). https://arxiv.org/abs/1903.12239
18. buildingregulariser. https://pypi.org/project/buildingregulariser/

A longer reference list (≈70 entries) is in the Indonesian project report (not included in this repository).

---

## 13. License

No license has been chosen yet, so by default no one else has permission to use, copy or modify this code.
Third-party code and libraries used here keep their own licenses: see [THIRD_PARTY.md](THIRD_PARTY.md).
