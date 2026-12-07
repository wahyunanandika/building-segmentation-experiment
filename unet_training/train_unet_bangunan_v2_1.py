#!/usr/bin/env python3
"""
train_unet_bangunan_v2_1.py
Turunan train_unet_bangunan_v2.py. Dataset (buat_dataset_unet_v2.py), model 3 kelas, dan
prediksi (prediksi_unet_v2.py) TIDAK berubah. Yang berubah hanya cara training, berdasarkan riset:

  1. Loss semua preset = per channel 2*BCE + Dice (BCEDiceLoss Open Cities), tidak lagi Dice saja.
     Dasar: selim_sef (SpaceNet 4): focal/BCE + soft dice "crucial"; cannab: Dice + 10*Focal;
     Google Open Buildings: weighted CE + Focal Tversky.
  2. Pembobotan tepi Gaussian pada BCE (Google Open Buildings, Sirko dkk. 2021, arXiv 2107.12283):
     W = 1 + c * Gaussian_sigma(E), paper memakai sigma=3, c=200; tanpa ini mAP -0,334 (efek
     terbesar di ablation mereka). E diambil dari channel border. --edge-c 0 = mati.
  3. Default --channel-weights 1 0.5 0.5 (body, border, contact), sama dengan default ComboLoss
     selim_sef (SpaceNet 4).
  4. --transform bisa memilih augmentasi; default train_transform_2 (lebih ringan) untuk semua preset.
Sisanya sama: Adam 1e-4, PolyLR, batch 6 x accum 4, AMP, checkpoint terbaik dari val loss,
--init dari checkpoint biner (v1 / Open Cities) atau v2.

Contoh:
  python train_unet_bangunan_v2_1.py --data "<folder>" ^
    --preset stage1-effb1 --init "<folder>\\best.pth" ^
    --out "<folder>"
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
    "stage1-effb1": dict(encoder="efficientnet-b1", loss="bce_dice+edge", transform="train_transform_2"),
    "stage3-srx50": dict(encoder="se_resnext50_32x4d", loss="bce_dice+edge", transform="train_transform_2"),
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


def gaussian_kernel1d(sigma, device):
    r = max(1, int(round(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def edge_weights(border, sigma, c):
    """Pembobotan tepi Google Open Buildings (Sirko dkk. 2021, arXiv 2107.12283):
    W = 1 + c * (E * Gaussian_sigma). E = piksel tepi instance; di sini diambil dari channel border
    (cincin tepi tiap bangunan), jadi garis sentuh dua rumah dempet mendapat bobot dari dua sisi.
    border: (B,H,W) 0/1 -> (B,H,W) float."""
    if c <= 0:
        return None
    k = gaussian_kernel1d(sigma, border.device)
    r = (len(k) - 1) // 2
    e = border[:, None].float()
    e = F.conv2d(F.pad(e, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    e = F.conv2d(F.pad(e, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return 1.0 + c * e[:, 0]


def make_loss(weights, sigma, c):
    """Per channel: 2*BCE(berbobot tepi) + Dice(eps=10) (= BCEDiceLoss Open Cities + bobot tepi).
    BCE berbobot dinormalisasi dengan rata-rata bobot supaya skalanya tetap sebanding dengan Dice;
    yang berubah adalah porsi relatif piksel dekat tepi."""
    def fn(logits, gt):
        w_map = edge_weights(gt[:, 1], sigma, c)
        total = 0.0
        for ch, w in enumerate(weights):
            if w == 0:
                continue
            lg, g = logits[:, ch], gt[:, ch]
            bce = F.binary_cross_entropy_with_logits(lg, g, reduction="none")
            bce = (bce * w_map).sum() / w_map.sum() if w_map is not None else bce.mean()
            total = total + w * (2 * bce + dice_loss(torch.sigmoid(lg), g, eps=10.0))
        return total
    return fn


def main():
    ap = argparse.ArgumentParser(description="Training U-Net bangunan v2.1 (BCE+Dice + bobot tepi)")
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
    ap.add_argument("--edge-sigma", type=float, default=3.0, help="sigma Gaussian pembobotan tepi (px)")
    ap.add_argument("--edge-c", type=float, default=200.0, help="konstanta c pembobotan tepi (0 = mati)")
    ap.add_argument("--transform", default=None, choices=sorted(TRANSFORMS),
                    help="ganti augmentasi preset (default preset: train_transform_2)")
    ap.add_argument("--channel-weights", type=float, nargs=3, default=[1.0, 0.5, 0.5],
                    metavar=("BODY", "BORDER", "CONTACT"))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--init", default=None, help="bobot awal .pth (v1, v2, atau Open Cities)")
    ap.add_argument("--no-pretrained", action="store_true", help="(untuk uji) tanpa bobot ImageNet")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = dict(PRESETS[a.preset])
    if a.transform:
        cfg["transform"] = a.transform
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
    loss_fn = make_loss(a.channel_weights, a.edge_sigma, a.edge_c)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (1 - e / epochs) ** 0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"[data] train {len(tr)} tile, valid {len(va)} tile, {len(tl)} iterasi/epoch "
          f"(batch {a.batch}, accum {a.accum} -> efektif {a.batch * a.accum})")
    print(f"[model] {a.preset}: Unet {cfg['encoder']} 3 kelas {CHANNELS}, loss 2*BCE(+bobot tepi sigma {a.edge_sigma}, c {a.edge_c})+Dice per channel "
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
