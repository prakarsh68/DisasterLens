"""M1b: image transforms for training and evaluation (torchvision)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_mean_std(model: Any = None) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """mean/std from a timm model's `pretrained_cfg` when available, else ImageNet defaults."""
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    mean = tuple(cfg.get("mean") or IMAGENET_MEAN)
    std = tuple(cfg.get("std") or IMAGENET_STD)
    return mean, std


def build_transforms(img_size: int = 224, train: bool = False,
                     mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD):
    """Train: random-resized crop, horizontal flip, colour jitter. Eval: resize + center crop.

    No vertical flips (disaster scenes have a meaningful up/down orientation).
    """
    from torchvision import transforms as T

    norm = [T.ToTensor(), T.Normalize(list(mean), list(std))]
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2, 0.05),
            *norm,
        ])
    return T.Compose([T.Resize(int(img_size * 256 / 224)), T.CenterCrop(img_size), *norm])
