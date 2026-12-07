# Third-party code and libraries

This repository has no license of its own yet (see README). The components below keep their own licenses.
Check each license again before publishing or redistributing.

| Component | Used for | Where | License (as known; verify) |
|---|---|---|---|
| qubvel / open-cities-challenge (1st place, Open Cities AI Challenge) | training/inference recipe: resample 0.1 m, 1024 px tiles, BCE+Dice, TTA, windowed predictor | `unet_training/` (adapted) | MIT |
| segmentation_models.pytorch | U-Net + ImageNet encoders | dependency | MIT |
| albumentations 2.0.8 | augmentation | dependency | MIT (last MIT release; later versions changed license) |
| ttach (idea) | d4 test-time augmentation | `unet_training/` | MIT |
| Shapely / GEOS | geometry, coverage_clean | dependency | BSD-3 / LGPL-2.1 |
| rasterio, GDAL | raster I/O | dependency | BSD-3 / MIT |
| scikit-image | watershed, h-maxima | dependency | BSD-3 |
| buildingregulariser | regularizing isolated buildings | dependency | see PyPI page |
| 3dfier (TU Delft) | LoD1 reconstruction | external executable, `lod1/` config | GPL-3.0 |
| cjio | CityJSON upgrade / CRS | external tool | MIT |
| SAM3 (Meta) | discontinued experiment | `sam3_lora_discontinued/` (weights not included) | SAM License (separate terms) |
| Sompote/SAM3_LoRA | LoRA training workflow | `sam3_lora_discontinued/` | see repository |
