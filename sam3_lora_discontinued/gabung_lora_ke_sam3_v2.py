#!/usr/bin/env python3
"""
gabung_lora_ke_sam3_v2.py
Turunan dari gabung_lora_ke_sam3.py (v1). Proses merge SAMA dengan v1 (fungsi merge_lora_linears dan
restore_multihead_attention dari merge_lora_weights.py repo, struktur sam3.pt asli ditulis ulang, hanya
detector.* yang diganti). Tambahan: --scales.

--scales s1 s2 ...
  Bobot hasil = W_asli + s * dW_LoRA. Caranya: tensor lora_B dikali s sebelum merge
  (dW = (lora_A @ lora_B)^T * alpha/rank, linear terhadap lora_B).
  s = 1.0 sama persis dengan merge v1. s < 1 menggeser model kembali ke arah sam3.pt asli
  (interpolasi bobot gaya WiSE-FT, Wortsman dkk. 2022, arXiv 2109.01903).
  Satu file .pt per nilai s: <out-prefix>_s025.pt, _s050.pt, _s075.pt, _s100.pt.

Ukuran tiap file sama dengan sam3.pt (~3,4 GB). Cek ruang disk sebelum membuat banyak skala.

Jalankan dari folder repo SAM3_LoRA (Python global):
  python gabung_lora_ke_sam3_v2.py --config config_bangunan_v2_light.yaml ^
      --lora "<folder>/best_lora_weights.pt" ^
      --out-prefix "<folder>" ^
      --scales 0.25 0.5 0.75 1.0

--config harus config yang SAMA dengan yang dipakai saat training (bagian lora).
"""
import argparse
import os
import shutil
import sys
import time

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lora_layers import LoRAConfig, apply_lora_to_model  # noqa: E402
from merge_lora_weights import merge_lora_linears, restore_multihead_attention  # noqa: E402


def merge_one(cfg, base, lora_path, scale, out):
    t0 = time.time()
    print(f"\n=== skala {scale} -> {out}")

    # 1. checkpoint asli (struktur ini yang ditulis ulang)
    print(f"[1/5] Membaca {base} ...")
    ckpt = torch.load(base, map_location="cpu", weights_only=True)
    inner = ckpt["model"] if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict) else ckpt
    det_keys = [k for k in inner if "detector" in k]
    print(f"      {len(inner)} key, {len(det_keys)} key detector")

    # 2. model dari sam3.pt lokal
    print("[2/5] Membangun model SAM3 dari sam3.pt lokal (CPU) ...")
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(
        device="cpu", compile=False, load_from_HF=False, checkpoint_path=base,
        bpe_path=os.path.join(HERE, "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz"),
        eval_mode=True)
    ref_keys = set(model.state_dict().keys())

    # 3. struktur LoRA sama dengan training, muat bobot LoRA (lora_B dikali skala)
    lc = cfg["lora"]
    print(f"[3/5] Memasang LoRA (rank {lc['rank']}, alpha {lc['alpha']}) dan memuat {lora_path} ...")
    model = apply_lora_to_model(model, LoRAConfig(
        rank=lc["rank"], alpha=lc["alpha"], dropout=0.0, target_modules=lc["target_modules"],
        apply_to_vision_encoder=lc["apply_to_vision_encoder"],
        apply_to_text_encoder=lc["apply_to_text_encoder"],
        apply_to_geometry_encoder=lc["apply_to_geometry_encoder"],
        apply_to_detr_encoder=lc["apply_to_detr_encoder"],
        apply_to_detr_decoder=lc["apply_to_detr_decoder"],
        apply_to_mask_decoder=lc["apply_to_mask_decoder"]))
    lora_sd = torch.load(lora_path, map_location="cpu", weights_only=True)
    model_lora = {k for k in model.state_dict() if "lora_" in k}
    file_lora = set(lora_sd)
    missing = sorted(model_lora - file_lora)
    unexpected = sorted(file_lora - set(model.state_dict()))
    if missing or unexpected:
        sys.exit("LoRA tidak cocok dengan config (bagian lora harus sama persis dengan saat training).\n"
                 f"  ada di model tapi tidak di file ({len(missing)}): {missing[:5]}\n"
                 f"  ada di file tapi tidak di model ({len(unexpected)}): {unexpected[:5]}")
    b_keys = [k for k in lora_sd if k.endswith("lora_B")]
    if not b_keys:
        sys.exit("Tidak ada tensor lora_B di file LoRA; skala tidak bisa diterapkan.")
    for k in b_keys:
        lora_sd[k] = lora_sd[k] * scale
    model.load_state_dict(lora_sd, strict=False)
    print(f"      {len(file_lora)} tensor LoRA dimuat, semuanya cocok; {len(b_keys)} lora_B dikali {scale}")

    # 4. merge (fungsi dari merge_lora_weights.py repo)
    print("[4/5] Merge LoRA ke bobot ...")
    n_lin = merge_lora_linears(model)
    n_mha = restore_multihead_attention(model)
    merged = model.state_dict()
    if set(merged) != ref_keys:
        sys.exit("Struktur model setelah merge tidak sama dengan SAM3 asli; file tidak ditulis.")
    print(f"      {n_lin} layer linear di-merge, {n_mha} MultiheadAttention dikembalikan")

    # 5. tulis ulang struktur sam3.pt asli dengan bobot detector hasil merge
    print("[5/5] Menulis file baru ...")
    replaced, changed, changed_parts, absent = 0, 0, {}, 0
    for k in det_keys:
        mk = k.replace("detector.", "")
        if mk not in merged:
            absent += 1
            continue
        new = merged[mk]
        old = inner[k]
        if tuple(new.shape) != tuple(old.shape):
            sys.exit(f"Bentuk tensor beda untuk {k}: {tuple(old.shape)} vs {tuple(new.shape)}")
        new = new.to(dtype=old.dtype).contiguous()
        if not torch.equal(new, old):
            changed += 1
            part = ".".join(mk.split(".")[:2])
            changed_parts[part] = changed_parts.get(part, 0) + 1
        inner[k] = new
        replaced += 1
    if changed == 0:
        sys.exit("Tidak ada bobot yang berubah setelah merge; file tidak ditulis (cek LoRA/config).")
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    need = os.path.getsize(base)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(out))).free
    if free < need * 1.1:
        sys.exit(f"Ruang disk kurang: butuh ±{need / 2**30:.1f} GB, tersisa {free / 2**30:.1f} GB.")
    tmp = out + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, out)

    print(f"Selesai dalam {time.time() - t0:.0f}s: {replaced} key detector ditulis, {changed} berubah")
    for p, n in sorted(changed_parts.items()):
        print(f"    {p}: {n}")
    if absent:
        print(f"  {absent} key detector tidak ada di model image (dibiarkan seperti aslinya)")
    print(f"  File: {out} ({os.path.getsize(out) / 2**30:.2f} GB)")


def main():
    ap = argparse.ArgumentParser(description="Merge LoRA ke sam3.pt dengan skala -> file .pt untuk plugin")
    ap.add_argument("--config", required=True, help="config training (bagian lora harus sama)")
    ap.add_argument("--lora", required=True, help="best_lora_weights.pt")
    ap.add_argument("--base", default=None, help="sam3.pt asli (default: model.checkpoint_path di config)")
    ap.add_argument("--out-prefix", required=True,
                    help="mis. .../sam3_bangunan_v2_light -> ..._s050.pt dst.")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    base = a.base or (cfg.get("model") or {}).get("checkpoint_path")
    for label, p in (("sam3.pt asli", base), ("LoRA", a.lora)):
        if not p or not os.path.exists(p):
            sys.exit(f"{label} tidak ditemukan: {p}")
    if any(s <= 0 or s > 2 for s in a.scales):
        sys.exit("Skala harus di rentang (0, 2]. Skala 0 = sam3.pt asli, tidak perlu di-merge.")

    outs = []
    for s in a.scales:
        out = f"{a.out_prefix}_s{int(round(s * 100)):03d}.pt"
        if os.path.abspath(out) == os.path.abspath(base):
            sys.exit("Output tidak boleh sama dengan sam3.pt asli (file asli harus tetap utuh).")
        outs.append((s, out))
    print(f"Akan dibuat {len(outs)} file, masing-masing ±{os.path.getsize(base) / 2**30:.1f} GB:")
    for s, out in outs:
        print(f"  skala {s}: {out}")

    for s, out in outs:
        merge_one(cfg, base, a.lora, s, out)

    print(f"\nsam3.pt asli tidak diubah: {base}")
    print("Di plugin: isi parameter 'Weights SAM3 (.pt)' dengan salah satu file di atas. "
          "Untuk kembali ke model asli, pilih lagi sam3.pt.")


if __name__ == "__main__":
    main()
