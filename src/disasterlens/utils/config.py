"""YAML config loading, deep merging and `--set key=value` CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict:
    """Load a YAML file into a dict (empty file -> {})."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge(base: dict, override: dict) -> dict:
    """Deep-merge `override` into a copy of `base`; nested dicts merge, other values replace."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_by_path(cfg: dict, dotted_key: str, value: Any) -> None:
    """Set `cfg["a"]["b"] = value` for `dotted_key="a.b"`, creating dicts as needed."""
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply CLI overrides like `phase2.lr_backbone=5e-5`; values are parsed as YAML scalars."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_by_path(out, key.strip(), _parse_scalar(raw.strip()))
    return out


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar, also accepting `5e-5` (which YAML 1.1 reads as a string)."""
    value = yaml.safe_load(raw) if raw else ""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value
