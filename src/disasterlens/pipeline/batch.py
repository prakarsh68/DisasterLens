"""Batched class probabilities of one checkpoint over a table of images (for tuning and evaluation)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from disasterlens.data.dataset import CrisisImageDataset, make_loader
from disasterlens.data.transforms import build_transforms
from disasterlens.models.factory import load_checkpoint
from disasterlens.models.train import predict


def predict_probs(checkpoint: str | Path, rows: pd.DataFrame, device: torch.device,
                  image_root: str | None = None, batch_size: int = 64,
                  num_workers: int = 2) -> pd.DataFrame:
    """DataFrame(image_id, prob_<label>...) for `rows` (needs image_id, image_path), in row order."""
    model, ckpt = load_checkpoint(checkpoint, device)
    labels = ckpt["label_map"]["labels"]
    frame = rows[["image_id", "image_path"]].assign(split="all", label_id=0).reset_index(drop=True)
    tf = build_transforms(ckpt["img_size"], False, ckpt["mean"], ckpt["std"])
    ds = CrisisImageDataset(frame, "all", tf, image_root=image_root, num_classes=len(labels))
    ev = predict(model, make_loader(ds, batch_size, False, num_workers), device,
                 amp=device.type == "cuda", desc=f"probs {Path(checkpoint).parent.name}")
    out = pd.DataFrame({"image_id": ds.image_ids})
    for i, lab in enumerate(labels):
        out[f"prob_{lab}"] = ev["probs"][:, i]
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def checkpoint_config(checkpoint: str | Path) -> dict:
    """Training config and label list stored in a checkpoint (without building the model)."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return {**ckpt.get("config", {}), "labels": ckpt["label_map"]["labels"]}
