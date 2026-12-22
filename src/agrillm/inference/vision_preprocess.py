"""
Shared preprocessing and augmentation for AgriLLM plant-disease vision classifier.

Used by BOTH training (`scripts/train_vision_classifier.py`, Colab notebook) and
inference (`src/agrillm/inference/vision_classifier.py`).

Inference pipeline (no center-crop, preserves lesions near edges):
  EXIF transpose -> RGB -> pad to square -> resize to target_size -> ImageNet normalize.
Optional TTA averages logits/probabilities over the padded image and its horizontal flip.
"""

from __future__ import annotations

import io
import random
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_PAD_COLOR = (114, 114, 114)


def pad_to_square(
    image: Image.Image,
    fill_color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
) -> Image.Image:
    """Apply EXIF transpose, convert to RGB, and pad to a square without cropping."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill_color)
    offset = ((side - w) // 2, (side - h) // 2)
    canvas.paste(img, offset)
    return canvas


def _pil_to_normalized_tensor(img: Image.Image, target_size: int = 224) -> torch.Tensor:
    resized = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


def preprocess_image(image: Image.Image, target_size: int = 224) -> torch.Tensor:
    """Preprocess a PIL Image into a [1, 3, target_size, target_size] float32 tensor."""
    squared = pad_to_square(image)
    return _pil_to_normalized_tensor(squared, target_size=target_size).unsqueeze(0)


def preprocess_image_tta(image: Image.Image, target_size: int = 224) -> torch.Tensor:
    """Return [2, 3, target_size, target_size] tensor: padded image + horizontal flip."""
    squared = pad_to_square(image)
    t_orig = _pil_to_normalized_tensor(squared, target_size=target_size)
    t_flip = _pil_to_normalized_tensor(ImageOps.mirror(squared), target_size=target_size)
    return torch.stack([t_orig, t_flip], dim=0)


class RandomJPEGCompression:
    """Simulate mobile/WhatsApp JPEG re-compression artifacts during training."""

    def __init__(self, quality_min: int = 40, quality_max: int = 95, p: float = 0.3) -> None:
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        q = random.randint(self.quality_min, self.quality_max)
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def composite_segmented_leaf(
    leaf_img: Image.Image,
    bg_color_range: tuple[tuple[int, int, int], tuple[int, int, int]] = ((40, 35, 25), (165, 155, 135)),
) -> Image.Image:
    """
    Replace near-black background in PlantVillage segmented images with a noisy
    earth/foliage-like background so the classifier doesn't overfit to studio black.
    """
    rgb = ImageOps.exif_transpose(leaf_img).convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    # PlantVillage segmented leaves have near-black (<=12) background
    mask = np.all(arr <= 12, axis=-1)
    if np.mean(mask) < 0.15:
        return rgb
    lo, hi = bg_color_range
    base = np.array([random.randint(lo[c], hi[c]) for c in range(3)], dtype=np.int16)
    noise = np.random.randint(-18, 19, size=arr.shape, dtype=np.int16)
    bg = np.clip(base + noise, 0, 255).astype(np.uint8)
    out = np.where(mask[..., None], bg, arr)
    return Image.fromarray(out, mode="RGB")


def build_eval_transform(target_size: int = 224) -> Callable[[Image.Image], torch.Tensor]:
    """Return deterministic eval transform matching `preprocess_image` (CHW tensor)."""
    def _tf(img: Image.Image) -> torch.Tensor:
        squared = pad_to_square(img)
        return _pil_to_normalized_tensor(squared, target_size=target_size)
    return _tf


def build_train_transform(target_size: int = 224) -> Callable[[Image.Image], torch.Tensor]:
    """
    Return training augmentation pipeline (requires torchvision).
    Includes EXIF transpose, RandomResizedCrop(0.35-1.0), flips, rotation,
    ColorJitter, blur, JPEG compression, ImageNet normalize, and RandomErasing.
    """
    from torchvision import transforms

    return transforms.Compose([
        transforms.Lambda(lambda im: ImageOps.exif_transpose(im).convert("RGB")),
        transforms.RandomResizedCrop(target_size, scale=(0.35, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
        RandomJPEGCompression(quality_min=40, quality_max=95, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
