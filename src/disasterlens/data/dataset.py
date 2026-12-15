"""M1b: PyTorch Dataset over the processed CSVs, loaders and class weights."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile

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


def class_weights(counts: Sequence[int], cap: float = 10.0) -> list[float]:
    """Inverse-frequency weights normalised to mean 1, then capped at `cap`.

    Classes with zero count get weight `cap` (they cannot occur in the loss anyway).
    """
    inv = [1.0 / c if c > 0 else 0.0 for c in counts]
    nonzero = [w for w in inv if w > 0]
    if not nonzero:
        raise ValueError("class_weights: all counts are zero")
    mean = sum(inv) / len(inv)
    return [min(w / mean, cap) if w > 0 else cap for w in inv]


class CrisisImageDataset(_TorchDataset):
    """Images + integer labels from a processed CrisisMMD CSV (official or LODO split)."""

    def __init__(self, csv_path: str | Path, split: str, transform: Callable | None = None,
                 image_root: str | Path | None = None, limit: int | None = None,
                 split_col: str = "split", num_classes: int | None = None) -> None:
        df = pd.read_csv(csv_path, dtype={"image_id": str})
        if split_col not in df.columns:
            raise KeyError(f"{csv_path}: no column {split_col!r} (columns: {list(df.columns)})")
        self.df = select_rows(df, split, split_col, limit)
        if self.df.empty:
            raise ValueError(f"{csv_path}: no rows for {split_col} == {split!r}")
        self.transform = transform
        self.paths = [remap_image_path(p, image_root) for p in self.df["image_path"]]
        self.labels: list[int] = self.df["label_id"].astype(int).tolist()
        self.image_ids: list[str] = self.df["image_id"].astype(str).tolist()
        self.num_classes = num_classes or int(df["label_id"].max()) + 1

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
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
