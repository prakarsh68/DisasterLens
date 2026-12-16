"""timm model creation, freezing helpers and checkpoint (de)serialisation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn

from disasterlens.data.transforms import resolve_mean_std


def create_model(backbone: str, num_classes: int, pretrained: bool = True,
                 head_init_std: float = 0.01, img_size: int | None = None) -> nn.Module:
    """Build a timm model with a fresh, small-initialised `num_classes` head.

    Some timm families (e.g. EfficientNet's goog init: U(±1/sqrt(fan_out))) give a 2-class head
    weights up to ±0.7, i.e. logits of ±8 at step 0. A N(0, 0.01) head with zero bias starts
    every backbone at an unbiased loss of ~ln(num_classes).
    `img_size` is passed to models that take it (ViTs resample their position embeddings);
    CNNs, which are resolution-agnostic, ignore it.
    """
    kwargs = {"pretrained": pretrained, "num_classes": num_classes}
    try:
        model = timm.create_model(backbone, **kwargs, **({"img_size": img_size} if img_size else {}))
    except TypeError:
        model = timm.create_model(backbone, **kwargs)
    reset_head(model, head_init_std)
    return model


def reset_head(model: nn.Module, std: float = 0.01) -> None:
    """Re-initialise every Linear layer of the classifier head: N(0, std) weights, zero bias."""
    head = model.get_classifier()
    for mod in [head, *head.modules()]:
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, std=std)
            nn.init.zeros_(mod.bias)


def get_data_config(model: nn.Module, img_size: int | None = None) -> dict:
    """img_size / mean / std for a model; `img_size` overrides the model default."""
    mean, std = resolve_mean_std(model)
    default = (getattr(model, "pretrained_cfg", None) or {}).get("input_size", (3, 224, 224))
    return {"img_size": int(img_size or default[-1]), "mean": list(mean), "std": list(std)}


def head_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters of the classifier head (`model.get_classifier()`)."""
    return list(model.get_classifier().parameters())


def freeze_backbone(model: nn.Module) -> None:
    """Freeze everything except the classifier head."""
    for p in model.parameters():
        p.requires_grad = False
    for p in head_parameters(model):
        p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Make every parameter trainable."""
    for p in model.parameters():
        p.requires_grad = True


def param_groups(model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float,
                 layer_decay: float | None = None) -> list[dict]:
    """AdamW groups: backbone (lower lr) and head (`lr_head`, always the last group).

    With `layer_decay` (e.g. 0.75), the backbone is split per layer via timm: the top backbone layer
    gets `lr_backbone` and each earlier layer is multiplied by `layer_decay` (biases/norms get no
    weight decay). Recommended for fine-tuning CLIP/ViT backbones.
    """
    head = head_parameters(model)
    head_ids = {id(p) for p in head}
    head_group = {"params": head, "lr": lr_head, "weight_decay": weight_decay}
    if not layer_decay:
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        return [{"params": backbone, "lr": lr_backbone, "weight_decay": weight_decay}, head_group]
    from timm.optim import param_groups_layer_decay

    groups = []
    for g in param_groups_layer_decay(model, weight_decay=weight_decay, layer_decay=layer_decay):
        params = [p for p in g["params"] if id(p) not in head_ids]
        if params:
            groups.append({"params": params, "weight_decay": g["weight_decay"],
                           "lr_scale": g["lr_scale"]})
    top = max(g["lr_scale"] for g in groups)
    for g in groups:
        g["lr"] = lr_backbone * g.pop("lr_scale") / top
    return [*groups, head_group]


def count_params_m(model: nn.Module) -> float:
    """Total parameter count in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def save_checkpoint(path: str | Path, model: nn.Module, backbone: str, label_map: dict,
                    data_cfg: dict, config: dict, metrics: dict,
                    state_dict: dict | None = None) -> Path:
    """Save the checkpoint dict described in PROJECT_SPEC §4.5."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "state_dict": state_dict if state_dict is not None else model.state_dict(),
        "backbone": backbone,
        "num_classes": len(label_map["labels"]),
        "label_map": label_map,
        "img_size": data_cfg["img_size"],
        "mean": list(data_cfg["mean"]),
        "std": list(data_cfg["std"]),
        "config": config,
        "metrics": metrics,
    }
    torch.save(ckpt, path)
    return path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"
                    ) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from a checkpoint; returns (model in eval mode on device, ckpt dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = create_model(ckpt["backbone"], ckpt["num_classes"], pretrained=False,
                         img_size=ckpt.get("img_size"))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
