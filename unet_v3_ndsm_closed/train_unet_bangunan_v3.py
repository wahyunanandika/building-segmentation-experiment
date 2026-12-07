#!/usr/bin/env python3
"""
train_unet_bangunan_v3.py
Turunan train_unet_bangunan_v2_1.py. Loss (per channel 2*BCE berbobot tepi + Dice), bobot tepi Gaussian,
preset, optimizer Adam, PolyLR, batch x accumulation, AMP, validasi, dan penyimpanan checkpoint SAMA.

Yang berubah hanya input: RGB + nDSM (4 channel), dari dataset buat_dataset_unet_v3.py.
  1. Model smp.Unet(in_channels=4). Dengan bobot ImageNet, smp (encoders/_utils.py, patch_first_conv)
     mengisi channel ke-4 dengan salinan bobot channel R lalu mengalikan semua bobot konvolusi pertama
     dengan 3/4. Dengan --init dari checkpoint 3 channel (mis. unet_srx50 biner), konvolusi pertama
     diperluas dengan aturan yang sama.
  2. Normalisasi: RGB dengan normalize() ImageNet seperti v2. nDSM dipotong 0..--ndsm-max (default 40 m)
     lalu dibagi --ndsm-max. Ini pilihan, bukan dari paper (paper yang dirujuk tidak menjelaskan
     normalisasi nDSM). Nilainya disimpan di checkpoint supaya prediksi memakai cara yang sama.
  3. Augmentasi: nDSM masuk albumentations sebagai target bertipe "mask". Akibatnya nDSM ikut semua
     transformasi geometri (skala, crop, flip, rotasi, distorsi) bersama RGB dan label, tetapi TIDAK
     ikut augmentasi warna/noise/blur. Interpolasi target mask = nearest, jadi tepi tinggi bisa sedikit
     bergerigi setelah rotasi/skala.

Dasar early fusion (nDSM sebagai band ke-4): Buyukdemircioglu dkk. 2022, ISPRS Annals V-2-2022, 211-218.

Contoh (setara unet_v21w_effb1, hanya ditambah nDSM):
  python train_unet_bangunan_v3.py --data "<folder>" ^
    --preset stage1-effb1 --lr 3e-4 --channel-weights 1 1 1 ^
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
from torch.utils.data import DataLoader, Dataset

from train_unet_bangunan_v2_1 import CHANNELS, PRESETS, make_loss
from transforms_bangunan import TRANSFORMS
from unet_common import normalize

IN_CHANNELS = 4


def build_unet3n(encoder, pretrained=True):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=IN_CHANNELS, classes=3, activation=None)


def first_conv_key(model):
    for k, v in model.state_dict().items():
        if v.ndim == 4 and v.shape[1] == IN_CHANNELS:
            return k
    raise SystemExit("Konvolusi pertama 4 channel tidak ditemukan.")


def load_init(model, path):
    """Muat bobot awal. Kepala output yang bentuknya beda dilewati (sama dengan v2_1).
    Konvolusi pertama 3 channel diperluas ke 4 dengan aturan patch_first_conv smp:
    channel ke-4 = salinan channel R, lalu semua bobot x 3/4."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    own = model.state_dict()
    fk = first_conv_key(model)
    if fk in sd and sd[fk].ndim == 4 and sd[fk].shape[1] == 3 and own[fk].shape[1] == IN_CHANNELS:
        w = sd[fk]
        nw = torch.empty(w.shape[0], IN_CHANNELS, *w.shape[2:], dtype=w.dtype)
        for i in range(IN_CHANNELS):
            nw[:, i] = w[:, i % 3]
        sd[fk] = nw * (3 / IN_CHANNELS)
        print(f"[model] {fk}: checkpoint 3 channel diperluas ke 4 (channel nDSM = salinan R, semua x 3/4)")
    use = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = [k for k in sd if k not in use]
    missing = [k for k in own if k not in use]
    if len(use) < 0.8 * len(own):
        raise SystemExit(f"--init {path}: hanya {len(use)}/{len(own)} key cocok. Encoder-nya beda dengan preset?")
    model.load_state_dict(use, strict=False)
    print(f"[model] bobot awal {path}: {len(use)} key dipakai, dilewati {skipped[:4]}, baru {missing[:4]}")


class SegmentationDataset3N(Dataset):
    """Seperti SegmentationDataset3 (v2/v2_1), ditambah tile nDSM dari <root>/ndsm (meter, float32)."""

    def __init__(self, root, ndsm_max, transform=None):
        self.images_dir = os.path.join(root, "images")
        self.masks_dir = os.path.join(root, "masks")
        self.ndsm_dir = os.path.join(root, "ndsm")
        if not os.path.isdir(self.ndsm_dir):
            raise SystemExit(f"{self.ndsm_dir} tidak ada. Pakai dataset dari buat_dataset_unet_v3.py.")
        self.ids = sorted(f for f in os.listdir(self.images_dir) if f.lower().endswith(".tif"))
        miss = [n for n in self.ids if not os.path.exists(os.path.join(self.ndsm_dir, n))]
        if miss:
            raise SystemExit(f"{len(miss)} tile tanpa nDSM di {self.ndsm_dir}, mis. {miss[:3]}")
        self.ndsm_max = float(ndsm_max)
        self.transform = transform
        if transform is not None:
            transform.add_targets({"border": "mask", "contact": "mask", "ndsm": "mask"})

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        with rasterio.open(os.path.join(self.images_dir, name)) as f:
            image = np.moveaxis(f.read([1, 2, 3]), 0, -1)
        with rasterio.open(os.path.join(self.masks_dir, name)) as f:
            if f.count < 3:
                raise SystemExit(f"{name}: mask {f.count} band. Pakai dataset dari buat_dataset_unet_v3.py.")
            body, border, contact = f.read(1), f.read(2), f.read(3)
        with rasterio.open(os.path.join(self.ndsm_dir, name)) as f:
            ndsm = f.read(1).astype(np.float32)
        if self.transform is not None:
            s = self.transform(image=image, mask=body, border=border, contact=contact, ndsm=ndsm)
            image, body, border, contact, ndsm = s["image"], s["mask"], s["border"], s["contact"], s["ndsm"]
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
        nd = np.clip(np.nan_to_num(np.asarray(ndsm, np.float32), nan=0.0), 0.0, self.ndsm_max) / self.ndsm_max
        nd = torch.from_numpy(np.ascontiguousarray(nd))[None].float()
        mask = torch.from_numpy(np.stack([body, border, contact]).astype(np.float32))
        return image, nd, mask


def make_input(img, nd, dev):
    """RGB 0-255 -> normalize ImageNet (sama dengan v2), lalu digabung dengan nDSM ternormalisasi."""
    return torch.cat([normalize(img.to(dev, non_blocking=True)), nd.to(dev, non_blocking=True)], 1)


def main():
    ap = argparse.ArgumentParser(description="Training U-Net bangunan v3 (RGB + nDSM, loss v2.1)")
    ap.add_argument("--data", required=True, help="folder output buat_dataset_unet_v3.py")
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
    ap.add_argument("--ndsm-max", type=float, default=40.0, help="nDSM dipotong 0..ini lalu dibagi ini (m)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--init", default=None, help="bobot awal .pth (3 channel v1/v2/v2_1 atau 4 channel v3)")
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

    info_p = os.path.join(a.data, "dataset_info.json")
    if os.path.exists(info_p):
        with open(info_p) as f:
            dinfo = json.load(f)
        p = dinfo.get("params", {})
        print(f"[data] dataset: border {p.get('border_px')} px, contact {p.get('contact_px')} px, "
              f"input {dinfo.get('input_channels')}")

    tr = SegmentationDataset3N(os.path.join(a.data, "train"), a.ndsm_max, TRANSFORMS[cfg["transform"]](a.crop))
    va = SegmentationDataset3N(os.path.join(a.data, "valid"), a.ndsm_max, None)
    if not len(tr) or not len(va):
        sys.exit("Folder train/valid kosong. Jalankan buat_dataset_unet_v3.py dulu.")
    pw = a.workers > 0
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, drop_last=True, pin_memory=True,
                    num_workers=a.workers, persistent_workers=pw)
    vl = DataLoader(va, batch_size=a.val_batch, shuffle=False, pin_memory=True,
                    num_workers=max(1, a.workers // 2) if pw else 0, persistent_workers=pw)

    model = build_unet3n(cfg["encoder"], pretrained=(not a.no_pretrained) and not a.init)
    if a.init:
        load_init(model, a.init)
    model.to(dev)
    loss_fn = make_loss(a.channel_weights, a.edge_sigma, a.edge_c)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (1 - e / epochs) ** 0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"[data] train {len(tr)} tile, valid {len(va)} tile, {len(tl)} iterasi/epoch "
          f"(batch {a.batch}, accum {a.accum} -> efektif {a.batch * a.accum})")
    print(f"[model] {a.preset}: Unet {cfg['encoder']} in_channels {IN_CHANNELS} (RGB + nDSM 0-{a.ndsm_max:g} m / "
          f"{a.ndsm_max:g}), 3 kelas {CHANNELS}, loss 2*BCE(+bobot tepi sigma {a.edge_sigma}, c {a.edge_c})+Dice "
          f"per channel (bobot {a.channel_weights}), {cfg['transform']}, crop {a.crop}, {epochs} epoch, "
          f"lr {a.lr}, AMP {'on' if use_amp else 'off'}, device {dev}")
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(vars(a), **cfg, epochs_run=epochs, channels=CHANNELS, in_channels=IN_CHANNELS,
                       ndsm_norm=dict(kind="clip_div", max=a.ndsm_max)), f, indent=2)

    hist, best = [], float("inf")
    t_all = time.time()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        t0, run_loss = time.time(), 0.0
        t_warm = None
        for i, (img, nd, y) in enumerate(tl):
            x = make_input(img, nd, dev)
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
            for img, nd, y in vl:
                x = make_input(img, nd, dev)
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
                  channels=CHANNELS, in_channels=IN_CHANNELS, ndsm_norm=dict(kind="clip_div", max=a.ndsm_max),
                  epoch=ep + 1, val_loss=vloss, iou=iou.tolist())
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
