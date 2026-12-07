# SAM3 + LoRA fine-tuning (DISCONTINUED)

Kept for reference only. **Do not use for production**; use the U-Net pipeline in `../unet_training/`.

## Why it was discontinued

| Run | Observation |
|---|---|
| SAM3 original, text prompt "building" | good per-pixel precision; weak on roofs under trees; often merges attached roofs |
| LoRA, Jatinangor labels only | worse than the original: dark roads detected as buildings, edge precision dropped |
| LoRA, 50/50 Jatinangor + original data | roofs under trees improved, per-pixel precision lost |
| U-Net trained on the **same noisy OBIA labels** | judged much better than any SAM3 variant by the digitization team: attached houses split, roofs under trees captured, no dark roads |

Conclusion: the U-Net is more robust to bad training labels than a LoRA-fine-tuned SAM3, and it improved further
once labels were re-digitized at pixel level (validation IoU 0.92 / 0.46 / 0.44). Practical costs of SAM3 also
weighed in: ~3.4 GB per merged checkpoint, LoRA restricted to the DETR decoder + mask decoder to fit 16 GB VRAM,
and a separate model license.

## What is here

| File | Purpose |
|---|---|
| `buat_dataset_coco_v2.py` | ortho + building labels + split areas → COCO dataset (random 50–90 m crops for train, 70 m for valid/test, masks eroded 1 px, courtyard crops repeated 3×) |
| `config_bangunan_v2_light.yaml` | training config: LoRA rank 8 on q/k/v/out_proj, DETR decoder + mask decoder only, lr 1e-5, 12 epochs, early stopping 3 |
| `train_sam3_lora_bangunan.py` | trainer (from the SAM3_LoRA repository workflow, used unchanged between v1 and v2) |
| `gabung_lora_ke_sam3_v2.py` | merge LoRA weights into a full `.pt` at several scales (0.25 / 0.5 / 0.75 / 1.0) |
| `PANDUAN_TRAINING_V2.md` | original step-by-step guide (Indonesian) |

## How it was run (for reproduction only)

Requirements: the SAM3 code (https://github.com/facebookresearch/sam3), the SAM3_LoRA repository
(https://github.com/Sompote/SAM3_LoRA) with its dependencies, and the original `sam3.pt` checkpoint (not included;
SAM3 has its own license and access terms).

```bat
:: 1) dataset (any folder)
python buat_dataset_coco_v2.py --ortho "<ortho>.tif" --building "<labels>.shp" ^
  --area "<area_split>.gpkg" --out "<work>\dataset_sam3_v2"

:: 2) training: copy config + trainer into the SAM3_LoRA folder, set the 3 paths marked "<--" in the config
cd /d "<SAM3_LoRA>"
python train_sam3_lora_bangunan.py --config config_bangunan_v2_light.yaml --device 0

:: 3) merge LoRA into full checkpoints (each ~3.4 GB)
python gabung_lora_ke_sam3_v2.py --config config_bangunan_v2_light.yaml ^
  --lora "<work>/training/bangunan_v2_light/best_lora_weights.pt" ^
  --out-prefix "<models>/sam3_bangunan_v2_light" --scales 0.25 0.5 0.75 1.0
```

Notes from the original runs: the `lora:` section must be identical for training and merging; ~1 s/it on an
RTX 4060 Ti (tens of s/it means VRAM spilled into shared memory); masks were eroded 1 px, so compare results with
and without a +0.1 m buffer. Evaluation was done in the QGIS plugin `bangunan_benchmark` (not included).
