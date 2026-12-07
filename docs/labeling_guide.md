# Labeling guide (training labels)

Label quality was the single biggest factor in this project (see `experiment_history.md`, E26–E32). These rules
are what produced the current model.

## Why pixel-level digitizing

The model computes its loss **per pixel** at 0.1 m. A label edge that is a few pixels off means the model is
penalized exactly when it is right. Labels derived from land-use maps or OBIA were off by several pixels and taught
the model those errors. Even a 1:1000 map has a positional tolerance of tens of centimetres, i.e. several pixels.

## Rules

1. **Digitize at pixel level, but keep the building's shape.**
   - Zoom in until pixels are clearly visible: from about **1:10 up to 1000:1** (one 10 cm pixel shown very large)
     to place each vertex exactly on the roof edge.
   - **Keep the building's shape; do not trace the pixel staircase.** Straight walls stay straight lines with
     vertices only at real corners, and right angles stay right angles. Pixel level decides *where* the edge is,
     not every pixel step.
   - Zoom back out regularly to check that the polygon still matches the building as a whole (outline, where one
     building ends and the next begins).
   - Trace the **visible outer roof edge** in the orthophoto, not a footprint from another map, and use this same
     edge rule everywhere. On an ortho that is not a true ortho, roof and footprint do not coincide; the roof is
     what the model sees.
2. **One building = one polygon.** Attached units each get their own polygon (a shophouse block of 4 units = 4 polygons).
   Shared walls should be one line: snap to the neighbour's vertices (QGIS snapping + topological editing).
3. **Buildings partly covered by trees.**
   - Tree covers a small part of the roof: digitize the full building shape, following the visible walls and
     corners, as if the tree were not there.
   - Tree covers **about half of the roof or more**: digitize **only the visible part** of the building. Labeling a
     large area of canopy as building teaches the model that trees are buildings, which damages training.
4. **Courtyards:** a building with an inner courtyard gets an interior ring.
5. **Completeness:** inside a split area, every building must be labeled. An unlabeled building teaches the model
   "this is not a building" (omission noise).
6. **Negatives:** rice fields, sports fields, bare land and dark roads are included simply by drawing a split area
   over them and **not** labeling anything there. Make sure there is truly no building (e.g. a small hut) inside.
7. **Variety over size:** prefer many small areas with different roof types, densities, large buildings, trees,
   rice fields, over one large homogeneous area.

## Split areas (`area_split.gpkg`)

- Polygon layer with a text field `split`: `train` or `valid` (optionally `test`).
- Same CRS as the ortho (any projected CRS; the scripts reproject).
- Keep the **validation polygon fixed** across runs. Training polygons can be added freely.
- Validation and training areas must not overlap; keep them apart so neighbouring tiles do not leak.

## Before training

Run `unet_training/rapikan_label_v1.py` (README 6.1). It fixes small overlaps and self-intersections, never closes
gaps, and lists what needs a human: large overlaps (`overlap_besar`), polygons that lost area (`lap_invalid`),
gaps < 10 cm (`lap_gap`, either slivers or real gaps).

## Using model output as a draft (optional)

Running the current model on a new area and correcting its polygons is faster than digitizing from scratch. The risk
is accepting lines that are "almost right", which puts model errors back into the labels. Correct with the same
strictness as rule 1.
