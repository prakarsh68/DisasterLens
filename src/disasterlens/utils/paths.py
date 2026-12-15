"""Path helpers: dataset-root remapping (Kaggle/Colab) and run naming."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

DEFAULT_IMAGE_ROOT = "data/raw/CrisisMMD"


def _norm(p: str | Path) -> str:
    """Forward-slash form of a path string, without a leading './' or trailing '/'."""
    s = str(p).replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.rstrip("/")


def remap_image_path(
    path: str | Path, image_root: str | Path | None, default_root: str = DEFAULT_IMAGE_ROOT
) -> Path:
    """Replace the leading `default_root` of a CSV image path with `image_root`.

    Paths that do not start with `default_root` are returned unchanged; `image_root=None` is a no-op.
    """
    p = _norm(path)
    if image_root is None:
        return Path(p)
    root, new_root = _norm(default_root), _norm(image_root)
    if p == root:
        return Path(new_root)
    if p.startswith(root + "/"):
        return Path(new_root + "/" + p[len(root) + 1 :]) if new_root else Path(p[len(root) + 1 :])
    return Path(p)


def run_name(task: str, backbone: str, now: datetime | None = None) -> str:
    """Run identifier `<task>_<backbone>_<YYYYmmdd-HHMM>`."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M")
    return f"{task}_{backbone}_{stamp}"
