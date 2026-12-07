#!/usr/bin/env python3
"""
train_unet_bangunan_v2.py
Turunan train_unet_bangunan.py (v1) untuk dataset 3 channel (buat_dataset_unet_v2.py).
Resep Open Cities tetap sama: preset encoder/loss/augmentasi, Adam 1e-4, PolyLR 50 epoch,
batch 6 x accumulation 4, AMP, valid tile 1024 tanpa augmentasi.

Yang berubah:
  - Model Unet classes=3 (body, border, contact), sigmoid per channel (multi-label).
  - Loss preset dihitung per channel lalu dijumlah dengan bobot --channel-weights (default 1 1 1).
    Dice dihitung per channel, jadi channel contact yang jarang tidak tenggelam oleh body.
  - Augmentasi: body dipakai sebagai `mask` (MaskDropout memilih objek dari body); border dan
    contact ikut sebagai target mask tambahan dengan transformasi geometri yang sama.
  - Checkpoint terbaik dipilih dari val loss (mencakup ketiga channel). Log juga mencetak
    IoU body dan IoU contact.
  - --init boleh berisi checkpoint biner (v1 atau Open Cities): encoder + decoder dipakai,
    kepala output 1 channel diganti kepala 3 channel baru.

Contoh:
  python train_unet_bangunan_v2.py --data "<folder>" ^
    --preset stage1-effb1 --out "<folder>" --quick
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from transforms_bangunan import TRANSFORMS
from unet_common import dice_loss, normalize

PRESETS = {
    "stage1-effb1": dict(encoder="efficientnet-b1", loss="dice", transform="train_transform_4"),
    "stage3-srx50": dict(encoder="se_resnext50_32x4d", loss="bce_dice", transform="train_transform_2"),
}
CHANNELS = ("body", "border", "contact")


def build_unet3(encoder, pretrained=True):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    classes=3, activation=None)


def load_init(model, path):
    """Muat bobot awal; lewati key yang bentuknya beda (kepala output 1 -> 3 channel)."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    own = model.state_dict()
    use = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = [k for k in sd if k not in use]
    missing = [k for k in own if k not in use]
    if len(use) < 0.8 * len(own):
        raise SystemExit(f"--init {path}: hanya {len(use)}/{len(own)} key cocok. Encoder-nya beda dengan preset?")
    model.load_state_dict(use, strict=False)
    print(f"[model] bobot awal {path}: {len(use)} key dipakai, dilewati {skipped[:4]}, baru {missing[:4]}")


class SegmentationDataset3(Dataset):
    def __init__(self, root, transform=None):
        self.images_dir = os.path.join(root, "images")
        self.masks_dir = os.path.join(root, "masks")
        self.ids = sorted(f for f in os.listdir(self.images_dir) if f.lower().endswith(".tif"))
        self.transform = transform
        if transform is not None:
            transform.add_targets({"border": "mask", "contact": "mask"})

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        with rasterio.open(os.path.join(self.images_dir, name)) as f:
            image = np.moveaxis(f.read([1, 2, 3]), 0, -1)
        with rasterio.open(os.path.join(self.masks_dir, name)) as f:
            if f.count < 3:
                raise SystemExit(f"{name}: mask {f.count} band. Pakai dataset dari buat_dataset_unet_v2.py.")
            body, border, contact = f.read(1), f.read(2), f.read(3)
        if self.transform is not None:
            s = self.transform(image=image, mask=body, border=border, contact=contact)
            image, body, border, contact = s["image"], s["mask"], s["border"], s["contact"]
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
        mask = torch.from_numpy(np.stack([body, border, contact]).astype(np.float32))
        return image, mask


def make_loss(kind, weights):
    def fn(logits, gt):
        total = 0.0
        for c, w in enumerate(weights):
            lg, g = logits[:, c], gt[:, c]
            pr = torch.sigmoid(lg)
            if kind == "dice":
                l = dice_loss(pr, g, eps=1e-7)
            else:  # bce_dice: 2*BCE + Dice(eps=10), sama dengan BCEDiceLoss Open Cities
                l = 2 * F.binary_cross_entropy_with_logits(lg, g) + dice_loss(pr, g, eps=10.0)
            total = total + w * l
        return total
    return fn


def main():
    ap = argparse.ArgumentParser(description="Training U-Net bangunan v2 (body/border/contact)")
    ap.add_argument("--data", required=True, help="folder output buat_dataset_unet_v2.py")
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--quick", action="store_true", help="uji cepat: 10 epoch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--val-batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--channel-weights", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                    metavar=("BODY", "BORDER", "CONTACT"))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--init", default=None, help="bobot awal .pth (v1, v2, atau Open Cities)")
    ap.add_argument("--no-pretrained", action="store_true", help="(untuk uji) tanpa bobot ImageNet")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = PRESETS[a.preset]
    epochs = 10 if a.quick else a.epochs
    if os.path.exists(os.path.join(a.out, "best.pth")):
        sys.exit(f"{a.out} sudah berisi hasil training. Pakai folder lain.")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_amp = (not a.no_amp) and dev.type == "cuda"
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    tr = SegmentationDataset3(os.path.join(a.data, "train"), TRANSFORMS[cfg["transform"]](a.crop))
    va = SegmentationDataset3(os.path.join(a.data, "valid"), None)
    if not len(tr) or not len(va):
        sys.exit("Folder train/valid kosong. Jalankan buat_dataset_unet_v2.py dulu.")
    pw = a.workers > 0
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, drop_last=True, pin_memory=True,
                    num_workers=a.workers, persistent_workers=pw)
    vl = DataLoader(va, batch_size=a.val_batch, shuffle=False, pin_memory=True,
                    num_workers=max(1, a.workers // 2) if pw else 0, persistent_workers=pw)

    model = build_unet3(cfg["encoder"], pretrained=(not a.no_pretrained) and not a.init)
    if a.init:
        load_init(model, a.init)
    model.to(dev)
    loss_fn = make_loss(cfg["loss"], a.channel_weights)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (1 - e / epochs) ** 0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"[data] train {len(tr)} tile, valid {len(va)} tile, {len(tl)} iterasi/epoch "
          f"(batch {a.batch}, accum {a.accum} -> efektif {a.batch * a.accum})")
    print(f"[model] {a.preset}: Unet {cfg['encoder']} 3 kelas {CHANNELS}, loss {cfg['loss']} per channel "
          f"(bobot {a.channel_weights}), {cfg['transform']}, crop {a.crop}, {epochs} epoch, "
          f"AMP {'on' if use_amp else 'off'}, device {dev}")
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(vars(a), **cfg, epochs_run=epochs, channels=CHANNELS), f, indent=2)

    hist, best = [], float("inf")
    t_all = time.time()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        t0, run_loss = time.time(), 0.0
        t_warm = None
        for i, (x, y) in enumerate(tl):
            x = normalize(x.to(dev, non_blocking=True))
            y = y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss / a.accum).backward()
            if (i + 1) % a.accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            run_loss += float(loss.detach())
            # ukur kecepatan SETELAH pemanasan (iterasi 10-29), bukan dari awal
            if ep == 0 and i == 9:
                t_warm = time.time()
            if ep == 0 and i == 29 and t_warm:
                spi = (time.time() - t_warm) / 20
                msg = f"  [kecepatan] {spi:.2f} s/it -> ±{spi * len(tl) / 60:.1f} menit/epoch, " \
                      f"±{spi * len(tl) * epochs / 3600:.2f} jam total (tanpa validasi)"
                if dev.type == "cuda":
                    free, total = torch.cuda.mem_get_info()
                    msg += f"; VRAM PyTorch {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, " \
                           f"bebas {free / 2**30:.1f}/{total / 2**30:.1f} GB"
                print(msg, flush=True)
        train_loss = run_loss / max(1, len(tl))
        sched.step()

        model.eval()
        vloss, inter, union = 0.0, np.zeros(3), np.zeros(3)
        with torch.no_grad():
            for x, y in vl:
                x = normalize(x.to(dev, non_blocking=True))
                y = y.to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                logits = logits.float()
                vloss += float(loss_fn(logits, y)) * len(x)
                pr = (torch.sigmoid(logits) > 0.5).float()
                inter += (pr * y).sum((0, 2, 3)).cpu().numpy()
                union += (pr + y - pr * y).sum((0, 2, 3)).cpu().numpy()
        vloss /= len(va)
        iou = inter / np.maximum(union, 1)
        dt = time.time() - t0
        rec = dict(epoch=ep + 1, train_loss=round(train_loss, 5), val_loss=round(vloss, 5),
                   iou_body=round(float(iou[0]), 4), iou_border=round(float(iou[1]), 4),
                   iou_contact=round(float(iou[2]), 4), lr=opt.param_groups[0]["lr"], seconds=round(dt, 1))
        hist.append(rec)
        ck = dict(state_dict=model.state_dict(), encoder=cfg["encoder"], preset=a.preset, classes=3,
                  channels=CHANNELS, epoch=ep + 1, val_loss=vloss, iou=iou.tolist())
        torch.save(ck, os.path.join(a.out, "last.pth"))
        tag = ""
        if vloss < best:
            best = vloss
            torch.save(ck, os.path.join(a.out, "best.pth"))
            tag = "  <- best"
        with open(os.path.join(a.out, "history.json"), "w") as f:
            json.dump(hist, f, indent=2)
        print(f"[epoch {ep + 1}/{epochs}] train {train_loss:.4f} | val loss {vloss:.4f} | IoU body {iou[0]:.4f} "
              f"border {iou[1]:.4f} contact {iou[2]:.4f} | {dt / 60:.1f} menit{tag}", flush=True)

    print(f"\nSelesai {(time.time() - t_all) / 3600:.2f} jam. Best val loss {best:.4f} -> "
          f"{os.path.join(a.out, 'best.pth')}")


if __name__ == "__main__":
    main()
