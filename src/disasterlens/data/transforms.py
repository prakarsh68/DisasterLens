"""M1b: image transforms for training and evaluation (torchvision)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_rgb(img: Image.Image, background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Convert to RGB, compositing transparent images (RGBA/LA/P+transparency) onto `background`.

    A plain `.convert("RGB")` drops alpha, which turns transparent backgrounds black.
    """
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, background)
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return img.convert("RGB")


def resolve_mean_std(model: Any = None) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """mean/std from a timm model's `pretrained_cfg` when available, else ImageNet defaults."""
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    mean = tuple(cfg.get("mean") or IMAGENET_MEAN)
    std = tuple(cfg.get("std") or IMAGENET_STD)
    return mean, std


def build_transforms(img_size: int = 224, train: bool = False,
                     mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD,
                     hflip: bool = True, policy: str | None = None):
    """Train: random-resized crop, horizontal flip, colour jitter. Eval: resize + center crop.

    No vertical flips (disaster scenes have a meaningful up/down orientation). `hflip=False` drops
    the horizontal flip too (mirrored text in memes/screenshots looks unnatural to CLIP-style
    models); `policy="trivial"` adds TrivialAugmentWide before the colour jitter.
    """
    from torchvision import transforms as T

    norm = [T.ToTensor(), T.Normalize(list(mean), list(std))]
    if train:
        if policy not in (None, "none", "trivial"):
            raise ValueError(f"Unknown augment policy {policy!r} (use none or trivial)")
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            *([T.RandomHorizontalFlip()] if hflip else []),
            *([T.TrivialAugmentWide()] if policy == "trivial" else []),
            T.ColorJitter(0.2, 0.2, 0.2, 0.05),
            *norm,
        ])
    return T.Compose([T.Resize(int(img_size * 256 / 224)), T.CenterCrop(img_size), *norm])
