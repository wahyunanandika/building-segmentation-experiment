"""
transforms_bangunan.py
Salinan train_transform_2 dan train_transform_4 dari Open Cities (qubvel, src/transforms.py),
ditulis ulang untuk albumentations==2.0.8 (rilis MIT terakhir). Kode asli memakai albumentations
lama; nama/parameter yang berubah diganti padanannya supaya perilakunya sama:

  asli                                        -> albumentations 2.0.8
  A.Flip(p)                                   -> OneOf[HorizontalFlip, VerticalFlip, Flip keduanya] (p)
                                                 (Flip lama memilih acak horizontal / vertikal / keduanya)
  A.Downscale(scale_min=.5, scale_max=.75)    -> A.Downscale(scale_range=(.5, .75))
  A.GaussNoise() default var_limit=(10, 50)   -> A.GaussNoise(std_range=(sqrt(10)/255, sqrt(50)/255))
                                                 (default 2.0.8 jauh lebih kuat, jadi diset eksplisit)
  A.IAASharpen()                              -> A.Sharpen()          (default alpha/lightness sama)
  A.IAAPerspective()                          -> A.Perspective()      (default scale (0.05, 0.1) sama)
  A.ShiftScaleRotate(scale_limit=.2, rotate_limit=45, border_mode=0, value=0)
                                              -> A.Affine(scale=(.8, 1.2), rotate=(-45, 45),
                                                 translate_percent=(-.0625, .0625), border_mode=0, fill=0)
  PadIfNeeded/MaskDropout value/image_fill_value/mask_fill_value -> fill / fill_mask
  post_transform (HWC -> CHW float32)        -> dikerjakan di Dataset

valid/test: tanpa augmentasi (sama dengan asli).
"""
import math

import albumentations as A
import cv2

_GN = dict(std_range=(math.sqrt(10) / 255, math.sqrt(50) / 255))


def _flip(p):
    return A.OneOf([
        A.HorizontalFlip(p=1),
        A.VerticalFlip(p=1),
        A.Compose([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)]),
    ], p=p)


def train_transform_2(crop=768):
    """crop 768 and hard augs."""
    return A.Compose([
        A.RandomScale(scale_limit=0.3, p=0.5),
        A.PadIfNeeded(crop, crop, border_mode=cv2.BORDER_REFLECT_101, p=1),
        A.RandomCrop(crop, crop, p=1.),
        _flip(0.75),
        A.Downscale(scale_range=(0.5, 0.75), p=0.05),
        # color transforms
        A.OneOf([
            A.RandomBrightnessContrast(p=1),
            A.RandomGamma(p=1),
            A.ChannelShuffle(p=0.2),
            A.HueSaturationValue(p=1),
            A.RGBShift(p=1),
        ], p=0.5),
        # noise transforms
        A.OneOf([
            A.GaussNoise(p=1, **_GN),
            A.MultiplicativeNoise(p=1),
            A.Sharpen(p=1),
            A.GaussianBlur(p=1),
        ], p=0.2),
    ])


def train_transform_4(crop=768):
    """crop 768 and very hard augs."""
    return A.Compose([
        A.Affine(scale=(0.8, 1.2), rotate=(-45, 45), translate_percent=(-0.0625, 0.0625),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.7),
        A.PadIfNeeded(crop, crop, border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=1.),
        A.RandomCrop(crop, crop, p=1.),
        _flip(0.75),
        A.Downscale(scale_range=(0.5, 0.75), p=0.05),
        A.MaskDropout(max_objects=3, fill=0, fill_mask=0, p=0.1),
        # color transforms
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1),
            A.RandomGamma(gamma_limit=(70, 130), p=1),
            A.ChannelShuffle(p=0.2),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=1),
            A.RGBShift(r_shift_limit=30, g_shift_limit=30, b_shift_limit=30, p=1),
        ], p=0.8),
        # distortion
        A.OneOf([
            A.ElasticTransform(p=1),
            A.OpticalDistortion(p=1),
            A.GridDistortion(p=1),
            A.Perspective(p=1),
        ], p=0.2),
        # noise transforms
        A.OneOf([
            A.GaussNoise(p=1, **_GN),
            A.MultiplicativeNoise(p=1),
            A.Sharpen(p=1),
            A.GaussianBlur(p=1),
        ], p=0.2),
    ])


TRANSFORMS = {"train_transform_2": train_transform_2, "train_transform_4": train_transform_4}
