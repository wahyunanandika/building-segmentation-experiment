# Experiment history (E1–E32)

Chronological. **Status** says whether the result is part of the current pipeline. IoU triples are
body / border / contact on the validation tiles. Numbers marked "synthetic" come from synthetic test data and only
compare mechanisms.

| # | Experiment | Result / evidence | Status |
|---|---|---|---|
| E1 | SAM3 + text prompt "building" (GeoOSAM, QGIS plugin `bangunan_benchmark` v0.2.x) | Good per-pixel precision, weak on roofs under trees, often merges attached roofs. | Baseline, later replaced |
| E2 | SAM3 LoRA fine-tune: Jatinangor only, and 50/50 with original data | Jatinangor only: dark roads detected, edge precision down, worse than original. 50/50: roofs under trees better, per-pixel precision down. | Discontinued |
| E3 | U-Net v1 binary (Open Cities replica) | IoU 0.743 (quick test). A row of 5 attached houses came out as 1 polygon. | Dropped |
| E4 | U-Net v2: 3 channels, Dice loss only | Contact channel collapsed (whole roof predicted as contact). Synthetic F1 0.07. | Replaced |
| E5 | v2.1: 2×BCE + Dice + edge weighting, label lines 2–3 px | Synthetic F1 0.95; on Jatinangor contact IoU stuck at ~0.16. | Replaced |
| E6 | v2.1 + dataset v2w (border 3 px, contact 5 px) | Contact IoU up to ~0.32–0.35. Ensemble effb1 + srx50. | **Used** (recipe) |
| E7 | Post-processing v2 / v2_1: seeds (body − contact) + watershed, mask from body threshold | Blobs on roofs became holes; broken lines merged houses. | Replaced (prob kept) |
| E8 | QGIS plugin algorithm 6 with old post-processing | ~3 h run due to an ortho-reading bug (fixed in v0.3.1). Regularization with 4 m damaged shapes. | On hold |
| E9 | Lower body threshold (0.4 / 0.3) | Almost identical; holes and merged houses remain. | Did not solve |
| E10 | Post-processing v2_2: line skeleton + gap closing (2.5 m) | Synthetic F1 0.977 / 0.878 (broken lines). False lines can split roofs. | Comparison only |
| E11 | Post-processing v2_3: watershed on line map + merge weak boundaries (OWT-UCM) | Synthetic F1 0.988 on normal and damaged prob, 0 holes. Judged very good on a test district. | **Used** |
| E12 | Inference at native GSD (< 5 cm) without resampling | Not run: model trained at 0.1 m with ±30% scale; objects 2× larger are out of range. Always resample to 0.1 m. | Decision |
| E13 | Holes on dark metal roofs | Body prob low (~0.3–0.5) but lines present. Workaround `--fill-holes` / `--min-frac`; rule "v2_4" pending. | Pending |
| E14 | buildingregulariser per building, 4 m | Too aggressive: features < 4 m lost, small houses damaged. | Dropped |
| E15 | QGIS Simplify coverage directly on raw output | "Coverage is not valid": 45,623 of 46,757 buildings had edges not matching neighbours. | Not usable directly |
| E16 | `rapikan_coverage.py`: coverage_clean + coverage_simplify | Valid coverage, 0 overlaps, vertices 10.98 M → 1.77 M. No right angles. | **Used** when right angles are not needed |
| E17 | A: buildingregulariser then re-close (coverage_clean) | Valid, but shared walls full of small kinks (6,454 edges < 0.5 m on a large test); some buildings split. | Comparison only |
| E18 | B: `regularisasi_ruas.py` (per wall segment) | Valid, 0 overlaps, 288 edges < 0.5 m, median IoU 0.955–0.972. Judged OK on a full district. | **Used** |
| E19 | nDSM check + CSF ground filter from DSM raster | Old DTM above DSM on 14.5% of the area; CSF climbs onto large roofs and canopy. | Dropped |
| E20 | nDSM = DSM − old DTM in QGIS Raster Calculator, negative → 0, 0.1 m grid | Transparent formula with a proven tool; 0% nodata in the training area. | Archived with v3 |
| E21 | Dataset v3 (lines 2/3 px) + v3 effb1 | Body 0.838; border/contact not comparable (thinner lines). | Archived (wrong setting) |
| E22 | Dataset v3w (3/5 px) + v3w effb1 | Epoch 50: 0.832 / 0.245 / 0.322 vs RGB-only 0.821 / 0.237 / 0.316. | Archived (nDSM closed) |
| E23 | v3w effb1 run with nDSM = 0 | Not far behind the run with nDSM. | Archived |
| E24 | v3w srx50 | Epoch 50: 0.841 / 0.257 / 0.342 vs RGB-only 0.824 / 0.248 / 0.326. | Archived |
| E25 | v3w ensemble on target district without nDSM | Not continued. | Closed |
| E26 | `rapikan_label_v1.py`: clean re-digitized labels (make_valid + coverage_clean, gaps not closed) | Synthetic test: overlaps become one line, real gaps kept, duplicates flagged. | **Used** |
| E27 | v2.1 effb1 on clean labels, batch 6 accum 4, 50 epochs | 0.083 / 0.006 / 0.017; optimizer never stepped (iterations per epoch < accum). | Failed (lesson) |
| E28 | Same, batch 4 accum 1, 50 epochs | 0.661 / 0.156 / 0.271; too few steps. | Replaced |
| E29 | Same, 300 epochs (3 train areas) | Epoch 300: 0.873 / 0.386 / 0.413; best val loss 2.844; plateau from ~epoch 150. | Used (`best.pth`) |
| E30 | Fine-tune from the old OBIA-trained model (`--init`) | Not run: risk of inheriting systematic OBIA errors. | Rejected |
| E31 | nDSM to fix rice-field false positives | With vs without nDSM: no visible difference. | Closed |
| E32 | 7 areas (6 train, 1 valid; adds houses near rice fields, fields not labeled), 200 epochs | Epoch 200: **0.917 / 0.459 / 0.444**; same valid area as E29. | **Used (current best)** |

## Notes on the last runs

- **E28 → E29:** same data and model; only the number of epochs changed. With few tiles one epoch is a few
  optimizer steps, and PolyLR decays the learning rate to 0 at the last epoch. Border/contact went from
  0.16 / 0.27 to 0.39 / 0.41 here, before any new data was added.
- **E29 → E32:** training areas doubled (3 → 6). Body 0.87 → 0.92 and border 0.39 → 0.46; contact only 0.41 → 0.44.
  Hypothesis, not checked: the new areas near rice fields contain fewer attached houses, so few new contact examples.
- **Why IoU rose overall:** consistent targets (edges always on roof edges), one line per shared wall after cleaning,
  and validation labels that are themselves correct (a correct model is no longer penalized by wrong OBIA labels).
- **Caveat:** one small validation area from the same ortho as training; expect lower numbers on a new district.
