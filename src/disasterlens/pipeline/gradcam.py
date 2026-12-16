"""Grad-CAM heatmaps for the predicted class (pytorch-grad-cam), overlaid on the original image.

The models see a centre crop (Resize(short side = size*256/224) then CenterCrop(size), see
data/transforms.py), so the heatmap is placed back onto that crop region of the original image.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Callable

import numpy as np
import torch
from PIL import Image
from torch import nn


def target_layer_for(model: nn.Module, backbone: str) -> nn.Module:
    """Layer whose activations Grad-CAM uses, per architecture family."""
    name = backbone.lower()
    if hasattr(model, "blocks") and hasattr(model, "patch_embed"):  # ViT family (incl. CLIP)
        return model.blocks[-1].norm1
    if name.startswith("resnet"):
        return model.layer4[-1]
    if name.startswith("convnext"):
        return model.stages[-1]
    if name.startswith("efficientnet"):
        return getattr(model, "conv_head", None) or model.blocks[-1]
    raise ValueError(f"no Grad-CAM target layer known for backbone {backbone!r}")


def vit_reshape_transform(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """Token sequence (B, prefix + h*w, C) -> feature map (B, C, h, w) for Grad-CAM."""
    n_prefix = int(getattr(model, "num_prefix_tokens", 1))
    h, w = model.patch_embed.grid_size

    def transform(t: torch.Tensor) -> torch.Tensor:
        t = t[:, n_prefix:, :]
        return t.reshape(t.size(0), h, w, t.size(2)).permute(0, 3, 1, 2)

    return transform


def compute_cam(model: nn.Module, backbone: str, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Grad-CAM map in [0, 1] with the model input's spatial size, for class `class_idx`."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    is_vit = hasattr(model, "blocks") and hasattr(model, "patch_embed")
    reshape = vit_reshape_transform(model) if is_vit else None
    # Grad-CAM needs gradients of the target layer's activations only. With the weights frozen and the input
    # requiring grad, backward does not allocate a .grad for every weight (for ViT-B: ~330 MB per model that
    # would stay in memory). The map is the same; requires_grad flags are restored afterwards.
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.requires_grad_(False)
    try:
        with GradCAM(model=model, target_layers=[target_layer_for(model, backbone)],
                     reshape_transform=reshape) as cam:
            grayscale = cam(input_tensor=x.detach().requires_grad_(True), targets=[ClassifierOutputTarget(class_idx)])
    finally:
        for p in trainable:
            p.requires_grad_(True)
    return np.clip(np.nan_to_num(grayscale[0]), 0.0, 1.0)


def crop_box(width: int, height: int, img_size: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the eval centre crop, in original-image pixels."""
    resize_short = int(img_size * 256 / 224)
    scale = resize_short / min(width, height)
    side = img_size / scale  # crop side measured in original pixels
    cx, cy = width / 2, height / 2
    left = max(0, round(cx - side / 2))
    top = max(0, round(cy - side / 2))
    return left, top, min(width, round(cx + side / 2)), min(height, round(cy + side / 2))


def overlay(image: Image.Image, cam: np.ndarray, img_size: int | None = None,
            alpha: float = 0.45, max_side: int | None = None) -> Image.Image:
    """Blend a jet-coloured heatmap onto `image` (same size as `image`).

    With `img_size`, the map covers only the model's centre-crop region; elsewhere the image is
    shown unchanged. With `max_side`, the result is downscaled (aspect kept) so its longer side
    is at most `max_side` px, keeping base64 payloads small.
    """
    from matplotlib import colormaps

    image = image.convert("RGB")
    w, h = image.size
    box = crop_box(w, h, img_size) if img_size else (0, 0, w, h)
    bw, bh = max(box[2] - box[0], 1), max(box[3] - box[1], 1)
    cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize(
        (bw, bh), Image.BILINEAR)
    heat = (colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3] * 255).astype(np.uint8)
    region = image.crop(box)
    blended = Image.blend(region, Image.fromarray(heat), alpha)
    out = image.copy()
    out.paste(blended, box[:2])
    if max_side and max(w, h) > max_side:
        scale = max_side / max(w, h)
        out = out.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return out


def to_base64_png(img: Image.Image) -> str:
    """PNG-encode `img` as a base64 string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
