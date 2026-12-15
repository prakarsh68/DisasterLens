"""Shared helpers for reading the CrisisMMD (Hugging Face) label files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

TASK_FOLDERS = ("informative", "humanitarian", "damage")
SPLITS = ("train", "dev", "test")


def load_config(path: str | Path = "configs/data.yaml") -> dict:
    """Load the YAML data config."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_records(path: str | Path) -> pd.DataFrame:
    """Read a split file that may be a JSON array, a JSON object wrapping a list, or JSON Lines."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return pd.DataFrame()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            # e.g. {"data": [...]} or {"rows": [...]}
            lists = [v for v in obj.values() if isinstance(v, list)]
            obj = lists[0] if lists else [obj]
        return pd.DataFrame(obj)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return pd.DataFrame(rows)


def find_split_file(root: Path, task: str, split: str) -> Path | None:
    """Locate <root>/<task>/<split>.json(l); return None if missing."""
    for ext in (".json", ".jsonl"):
        p = root / task / f"{split}{ext}"
        if p.exists():
            return p
    return None


def normalize_label(value) -> str | None:
    """Lower-case, strip and snake_case a raw label. Ints are kept as their string form."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip().lower()
    for ch in (" ", "-", ",", "/"):
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or None


def image_path_column(df: pd.DataFrame) -> str | None:
    """Pick the column holding the relative image path."""
    for col in ("image_path", "image"):
        if col in df.columns and df[col].map(lambda v: isinstance(v, str)).any():
            return col
    return None


def resolve_image(root: Path, rel: str) -> Path:
    """Resolve an image path from the label file against the dataset root."""
    rel = str(rel).replace("\\", "/").lstrip("./")
    return root / rel
