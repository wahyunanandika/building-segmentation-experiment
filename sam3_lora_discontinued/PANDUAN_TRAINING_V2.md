# Panduan training SAM3 bangunan v2 (light)

Semua dijalankan di **Command Prompt dengan Python global** (3.11.9, torch 2.9.1+cu128). Tanpa venv, conda, atau WSL. Semua file v1 tetap ada dan tidak diubah.

## File

| File | Fungsi | Taruh di |
|---|---|---|
| `buat_dataset_coco_v2.py` | ortho + SHP + area_split → dataset COCO v2 | Folder mana saja |
| `config_bangunan_v2_light.yaml` | Parameter training v2 | Folder repo `SAM3_LoRA` |
| `gabung_lora_ke_sam3_v2.py` | Merge LoRA ke `.pt` dengan beberapa skala | Folder repo `SAM3_LoRA` |
| `train_sam3_lora_bangunan.py` | Trainer v1, **dipakai ulang tanpa perubahan** | Sudah ada di folder repo |

## Beda v1 → v2

| Bagian | v1_light | v2_light |
|---|---|---|
| Label | Ada bangunan ber-courtyard tanpa ring | Ring sudah diperbaiki |
| Crop train | 70 m tetap, overlap 25% | Acak 50–90 m, pusat tiap 70 m (tanpa overlap) |
| Crop valid/test | 70 m | 70 m (sama) |
| Mask | Apa adanya | Dikikis 1 px (celah antar bangunan berdempetan) |
| Crop ber-courtyard (train) | 1× | 3× |
| Scope LoRA | DETR decoder + mask decoder | Sama |
| Learning rate | 5e-5 | 1e-5 |
| Epoch maks | 15 | 12 (patience 3) |
| Merge | Skala 1,0 | Skala 0,25 / 0,5 / 0,75 / 1,0 |

---

## Langkah 1: buat dataset v2

```
python buat_dataset_coco_v2.py ^
  --ortho "<folder>\jatinangor_clip.tif" ^
  --building "<folder>\building.shp" ^
  --area "<folder>\area_split.gpkg" ^
  --out "<folder>"
```

Yang dicek di layar:
- Baris `[bangunan] ... N punya interior ring`: N harus sesuai jumlah bangunan ber-courtyard yang sudah Anda perbaiki.
- Ringkasan `[train]`: jumlah `crop ber-courtyard` lebih dari 0.

Yang dicek di folder `dataset_jatinangor_v2\preview\train`:
- File berawalan `courtyard_`: outline kuning harus membentuk cincin + lingkaran dalam terpisah (seperti `panduan_label_bangunan.md`), bukan satu cakram.
- File lainnya: outline pas di tepi atap, bangunan berdempetan punya garis masing-masing.

## Langkah 2: training

1. Salin `config_bangunan_v2_light.yaml` ke `<folder>\SAM3_LoRA`.
2. **Bandingkan bagian `lora:` dengan config v1_light di komputer Anda.** File ini disusun dari nilai di rangkuman (rank 8, q/k/v/out_proj, hanya DETR decoder + mask decoder). Kalau config v1_light Anda berbeda, samakan dulu.
3. Jalankan:
   ```
   cd /d <folder>
   python train_sam3_lora_bangunan.py --config config_bangunan_v2_light.yaml --device 0
   ```
4. Yang dicek di awal: baris `[bangunan] batas VRAM PyTorch ...` muncul, dan kecepatan sekitar 1 s/it seperti v1. Kalau ternyata puluhan s/it, VRAM meluap ke Shared GPU memory, jadi hentikan dan kabari.

Hasil di `<folder> `best_lora_weights.pt`, `last_lora_weights.pt`, `val_stats.json`.

## Langkah 3: merge dengan beberapa skala

1. Salin `gabung_lora_ke_sam3_v2.py` ke folder repo `SAM3_LoRA`.
2. Jalankan:
   ```
   cd /d <folder>
   python gabung_lora_ke_sam3_v2.py --config config_bangunan_v2_light.yaml ^
     --lora "<folder>/best_lora_weights.pt" ^
     --out-prefix "<folder>" ^
     --scales 0.25 0.5 0.75 1.0
   ```

Hasilnya `sam3_bangunan_v2_light_s025.pt`, `_s050.pt`, `_s075.pt`, `_s100.pt`.

**Ruang disk:** tiap file seukuran `sam3.pt` (sekitar 3,4 GB), jadi 4 skala butuh sekitar 14 GB. Script berhenti sendiri kalau ruang kurang. Kalau disk terbatas, mulai dengan `--scales 0.5 1.0`.

## Langkah 4: evaluasi

Di plugin `bangunan_benchmark`, untuk setiap model (`sam3.pt` asli, `sam3_bangunan_v1_light.pt`, dan file v2):
1. Algoritma 4 (persil) di area test Jatinangor dan di maleer.
2. Algoritma 3 (evaluate) terhadap SHP ground truth di area yang sama.
3. Catat F1 dan IoU per model.

**Catatan erosi:** model v2 belajar dari mask yang dikikis 1 px (sekitar 10 cm di ortho 10 cm), jadi poligonnya cenderung sedikit lebih kecil dari ground truth. Untuk perbandingan yang adil, evaluasi hasil v2 dua kali: apa adanya, dan setelah **Buffer +0,1 m** (Vector geometry → Buffer, join style Miter). Pakai angka yang lebih baik dan catat versi mana yang dipakai.

---

## Catatan learning rate (perlu keputusan)

Nilai 1e-5 diambil dari paper fine-tune SAM3 remote sensing (arXiv 2512.15564). Paper itu membuka **seluruh** bobot mask decoder, bukan LoRA. Untuk LoRA, learning rate umumnya lebih besar karena yang dilatih hanya matriks kecil. Akibatnya, di 1e-5 model bisa bergerak terlalu sedikit dari `sam3.pt` asli (undertraining).

Alternatifnya: tetap 5e-5 seperti v1, lalu andalkan skala merge (0,25–0,75) sebagai pengaman generalisasi. Cara mengganti: ubah satu baris `learning_rate` di config.

Tanda undertraining di `val_stats.json`: val loss hampir tidak turun dari epoch 1 dan masih menurun saat epoch 12 berakhir.
