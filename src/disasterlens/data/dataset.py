"""M1b: PyTorch Dataset over the processed CSVs, loaders and class weights."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile

from disasterlens.data.transforms import to_rgb
from disasterlens.utils.paths import remap_image_path

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:  # torch is optional at import time so pure helpers stay testable without it
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover
    _TorchDataset = object


def select_rows(df: pd.DataFrame, split: str, split_col: str = "split",
                limit: int | None = None) -> pd.DataFrame:
    """Rows of one split; with `limit`, a deterministic round-robin of the first rows per class.

    Round-robin across classes (in label_id order) keeps small subsets roughly balanced and
    guarantees every class appears when `limit >= n_classes`.
    """
    sub = df[df[split_col] == split].reset_index(drop=True)
    if limit is None or limit >= len(sub):
        return sub
    rank = sub.groupby("label_id").cumcount()
    order = sub.assign(_rank=rank).sort_values(["_rank", "label_id"], kind="stable")
    return order.head(limit).drop(columns="_rank").sort_index().reset_index(drop=True)


def filter_label_conf(df: pd.DataFrame, split: str, split_col: str,
                      min_conf: float) -> tuple[pd.DataFrame, int]:
    """Drop rows of `split` whose annotator agreement `label_conf` is below `min_conf`.

    Meant for the training split only (never filter dev/test). Returns (frame, n_dropped).
    """
    if "label_conf" not in df.columns:
        raise KeyError("min_label_conf needs a `label_conf` column (re-run prepare with "
                       "label_conf_column set in configs/data.yaml)")
    drop = (df[split_col] == split) & (df["label_conf"].astype(float) < min_conf)
    return df[~drop], int(drop.sum())


def ordinal_soft_target(label_id: int, conf: float | None, num_classes: int,
                        min_conf: float = 0.5) -> list[float]:
    """Soft target for an ordinal label, using annotator agreement `conf` (fraction for the label).

    The labelled class keeps `conf` (clipped to [min_conf, 1]; missing conf = 1). The rest
    (1 - conf) goes to the adjacent classes in label_id order, split equally when there are two:
    annotators who disagreed most likely chose a neighbouring severity. Sums to 1.
    """
    if not 0 <= label_id < num_classes:
        raise ValueError(f"label_id {label_id} outside 0..{num_classes - 1}")
    c = 1.0 if conf is None or math.isnan(conf) else min(max(float(conf), min_conf), 1.0)
    target = [0.0] * num_classes
    target[label_id] = c
    neighbours = [j for j in (label_id - 1, label_id + 1) if 0 <= j < num_classes]
    if not neighbours:
        target[label_id] = 1.0
        return target
    for j in neighbours:
        target[j] = (1.0 - c) / len(neighbours)
    return target


def class_weights(counts: Sequence[int], cap: float = 10.0, power: float = 1.0) -> list[float]:
    """Inverse-frequency weights (1 / count**power) normalised to mean 1, then capped at `cap`.

    `power=1` is plain inverse frequency; `power=0.5` (inverse sqrt) is a softer re-weighting.

    Classes with zero count get weight `cap` (they cannot occur in the loss anyway).
    """
    inv = [1.0 / c**power if c > 0 else 0.0 for c in counts]
    nonzero = [w for w in inv if w > 0]
    if not nonzero:
        raise ValueError("class_weights: all counts are zero")
    mean = sum(inv) / len(inv)
    return [min(w / mean, cap) if w > 0 else cap for w in inv]


class CrisisImageDataset(_TorchDataset):
    """Images + integer labels from a processed CrisisMMD CSV (official or LODO split).

    `csv_path` may also be an in-memory DataFrame with the same columns.
    """

    def __init__(self, csv_path: str | Path | pd.DataFrame, split: str, transform: Callable | None = None,
                 image_root: str | Path | None = None, limit: int | None = None,
                 split_col: str = "split", num_classes: int | None = None,
                 min_label_conf: float | None = None,
                 soft_targets: dict | None = None) -> None:
        is_frame = isinstance(csv_path, pd.DataFrame)
        src = "<DataFrame>" if is_frame else str(csv_path)
        df = csv_path.copy() if is_frame else pd.read_csv(csv_path, dtype={"image_id": str})
        if split_col not in df.columns:
            raise KeyError(f"{src}: no column {split_col!r} (columns: {list(df.columns)})")
        self.n_label_conf_dropped = 0
        if min_label_conf:
            df, self.n_label_conf_dropped = filter_label_conf(df, split, split_col, min_label_conf)
        self.df = select_rows(df, split, split_col, limit)
        if self.df.empty:
            raise ValueError(f"{src}: no rows for {split_col} == {split!r}")
        self.transform = transform
        self.paths = [remap_image_path(p, image_root) for p in self.df["image_path"]]
        self.labels: list[int] = self.df["label_id"].astype(int).tolist()
        self.image_ids: list[str] = self.df["image_id"].astype(str).tolist()
        self.num_classes = num_classes or int(df["label_id"].max()) + 1
        self.soft_targets: list[list[float]] | None = None
        if soft_targets and soft_targets.get("enabled", True):
            if "label_conf" not in self.df.columns:
                raise KeyError("soft_targets needs a `label_conf` column")
            min_conf = float(soft_targets.get("min_conf", 0.5))
            self.soft_targets = [
                ordinal_soft_target(y, c, self.num_classes, min_conf)
                for y, c in zip(self.labels, self.df["label_conf"].astype(float), strict=True)
            ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            img = to_rgb(im)
        if self.transform is not None:
            img = self.transform(img)
        if self.soft_targets is not None:  # probability target for CrossEntropyLoss
            import torch
            return img, torch.tensor(self.soft_targets[idx], dtype=torch.float32)
        return img, self.labels[idx]

    def class_counts(self) -> list[int]:
        """Number of samples per label_id (length = num_classes)."""
        counts = [0] * self.num_classes
        for y in self.labels:
            counts[y] += 1
        return counts


def make_loader(dataset, batch_size: int, train: bool, num_workers: int = 2,
                weighted_sampler: bool = False, seed: int = 42):
    """DataLoader; train shuffles (or uses a WeightedRandomSampler), eval keeps order."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    sampler, shuffle = None, train
    if train and weighted_sampler:
        counts = dataset.class_counts()
        per_class = [1.0 / c if c else 0.0 for c in counts]
        weights = torch.tensor([per_class[y] for y in dataset.labels], dtype=torch.double)
        gen = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=gen)
        shuffle = False
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
        num_workers=num_workers, persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(), drop_last=False,
    )
