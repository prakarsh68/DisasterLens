"""Writing run artefacts: resolved config, metrics, history and git commit."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import yaml


def git_commit() -> str:
    """Current git commit hash (with `-dirty` suffix if the tree has changes), or 'unknown'."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_json(path: str | Path, obj: dict) -> None:
    """Pretty-print JSON to `path` (creating parent dirs)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_yaml(path: str | Path, obj: dict) -> None:
    """Dump YAML to `path` (creating parent dirs)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")


def write_history(path: str | Path, rows: list[dict]) -> None:
    """Per-epoch history rows to CSV."""
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
