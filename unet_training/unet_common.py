"""
unet_common.py
Bagian yang HARUS sama antara buat_dataset_unet.py, train_unet_bangunan.py, dan prediksi_unet.py.

Disalin dari solusi juara 1 Open Cities AI Challenge (qubvel/open-cities-challenge, MIT):
  - normalisasi input  : src/training/runner.py  (GPUNormRunner, mean/std ImageNet skala 0-255)
  - model              : smp.Unet(encoder, classes=1), output sigmoid
  - loss               : losses.py (BCEDiceLoss = 2*BCE + Dice(eps=10); DiceLoss eps=1e-7)

Perbedaan teknis yang disengaja (hasil matematis sama):
  - Model mengeluarkan logit; sigmoid dipasang di loss/prediksi. BCE dihitung dengan
    binary_cross_entropy_with_logits (= BCE pada sigmoid, tapi stabil di mixed precision).
    Key state_dict tetap sama dengan checkpoint Open Cities (aktivasi sigmoid smp tidak punya bobot).
"""
import math

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

TARGET_GSD = 0.1  # m/piksel, sama dengan Open Cities ("resample to 0.1 m/pixel")
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)


# ---------------------------------------------------------------------------
# Ortho -> raster virtual 0,1 m (dipakai dataset DAN prediksi supaya identik)
# ---------------------------------------------------------------------------
def open_resampled(src, gsd=TARGET_GSD):
    """Kembalikan (raster, info). Kalau GSD ortho sudah 0,1 m, raster = src apa adanya.
    Kalau tidak, WarpedVRT di CRS yang sama dengan piksel 0,1 m.
    Resampling: 'average' kalau ortho lebih halus (mis. 5 cm -> 10 cm), 'bilinear' kalau lebih kasar."""
    if src.crs is None or not src.crs.is_projected:
        raise SystemExit("Ortho harus ber-CRS projected (meter), mis. UTM 48S / TM-3.")
    res_x, res_y = abs(src.transform.a), abs(src.transform.e)
    info = dict(gsd_asli=(res_x, res_y), resampling=None)
    if abs(res_x - gsd) < 1e-6 and abs(res_y - gsd) < 1e-6:
        return src, info
    left, bottom, right, top = src.bounds
    width = int(math.ceil((right - left) / gsd))
    height = int(math.ceil((top - bottom) / gsd))
    transform = rasterio.Affine(gsd, 0, left, 0, -gsd, top)
    rs = Resampling.average if max(res_x, res_y) < gsd else Resampling.bilinear
    vrt = WarpedVRT(src, crs=src.crs, transform=transform, width=width, height=height,
                    resampling=rs, src_nodata=src.nodata, nodata=src.nodata)
    info["resampling"] = rs.name
    return vrt, info


def read_rgb(raster, window):
    """Baca band 1-3 sebagai uint8 (H,W,3) + mask valid (H,W).
    Sama dengan Open Cities: nilai piksel mentah, tanpa normalisasi per crop.
    Valid = alpha > 0 (kalau ada band 4) dan bukan nodata; piksel tidak valid diisi 0."""
    if raster.dtypes[0] != "uint8":
        raise SystemExit(f"Ortho bertipe {raster.dtypes[0]}, bukan uint8. Konversi dulu ke 8-bit "
                         "(model Open Cities dilatih dengan RGB 8-bit).")
    bands = [1, 2, 3] if raster.count >= 3 else [1, 1, 1]
    h, w = int(window.height), int(window.width)
    arr = np.zeros((3, h, w), np.uint8)
    valid = np.zeros((h, w), bool)
    # baca boundless manual (WarpedVRT tidak mengizinkan boundless): bagian di dalam raster saja
    c0, r0 = int(window.col_off), int(window.row_off)
    ic0, ir0 = max(c0, 0), max(r0, 0)
    ic1, ir1 = min(c0 + w, raster.width), min(r0 + h, raster.height)
    if ic1 <= ic0 or ir1 <= ir0:
        return np.moveaxis(arr, 0, -1).copy(), valid
    inner = Window(ic0, ir0, ic1 - ic0, ir1 - ir0)
    ys, xs = slice(ir0 - r0, ir1 - r0), slice(ic0 - c0, ic1 - c0)
    part = raster.read(bands, window=inner)
    arr[:, ys, xs] = part
    v = np.ones(part.shape[1:], bool)
    if raster.count >= 4:
        v &= raster.read(4, window=inner) > 0
    if raster.nodata is not None:
        v &= ~np.all(part == raster.nodata, axis=0)
    valid[ys, xs] = v
    arr = np.moveaxis(arr, 0, -1).copy()
    arr[~valid] = 0
    return arr, valid


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_unet(encoder, pretrained=True):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    classes=1, activation=None)


def normalize(x):
    """x: tensor float (B,3,H,W) skala 0-255 -> dinormalisasi seperti GPUNormRunner."""
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).reshape(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).reshape(1, 3, 1, 1)
    return (x - mean) / std


def load_checkpoint(path, encoder=None, device="cpu"):
    """Muat checkpoint kita atau checkpoint Open Cities (best.pth, key 'state_dict').
    encoder wajib diisi untuk checkpoint Open Cities (tidak menyimpan nama encoder)."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # checkpoint lama (2020) menyimpan objek non-tensor; hanya pakai file dari sumber tepercaya
        print(f"  [info] {path}: dimuat dengan weights_only=False (checkpoint format lama)")
        ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    enc = encoder or (ck.get("encoder") if isinstance(ck, dict) else None)
    if not enc:
        raise SystemExit(f"{path}: nama encoder tidak tersimpan. Tulis sebagai ENCODER=PATH, "
                         "mis. efficientnet-b1=...\\best.pth")
    model = build_unet(enc, pretrained=False)
    res = model.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"\n[ERROR] key checkpoint tidak cocok dengan smp.Unet({enc}):")
        print(f"  hilang ({len(res.missing_keys)}): {res.missing_keys[:8]}")
        print(f"  berlebih ({len(res.unexpected_keys)}): {res.unexpected_keys[:8]}")
        raise SystemExit("Kirim pesan ini ke Claude; jangan pakai model yang bobotnya tidak lengkap.")
    return model.to(device).eval(), enc


# ---------------------------------------------------------------------------
# Loss & metrik (salinan losses.py / functional.py smp lama, per batch, threshold=None)
# ---------------------------------------------------------------------------
def dice_loss(prob, gt, eps=1e-7):
    tp = (gt * prob).sum()
    fp = prob.sum() - tp
    fn = gt.sum() - tp
    score = (2 * tp + eps) / (2 * tp + fn + fp + eps)
    return 1 - score


def bce_dice_loss(logits, gt):
    """BCEDiceLoss Open Cities: 2 * BCE + Dice(eps=10)."""
    bce = F.binary_cross_entropy_with_logits(logits, gt)
    return 2 * bce + dice_loss(torch.sigmoid(logits), gt, eps=10.0)


def dice_only_loss(logits, gt):
    """DiceLoss Open Cities (stage 1): eps default 1e-7."""
    return dice_loss(torch.sigmoid(logits), gt, eps=1e-7)


LOSSES = {"dice": dice_only_loss, "bce_dice": bce_dice_loss}
