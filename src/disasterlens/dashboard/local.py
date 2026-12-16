"""In-process backend for the dashboard: the same interface as ApiClient, but the models run inside the
Streamlit process. Used where only one process can run (Streamlit Community Cloud).

Checkpoints named in the pipeline config, and the demo images, are downloaded from a Hugging Face model
repo when they are missing locally (configs/dashboard.yaml -> local_backend).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from disasterlens.dashboard.client import ApiError
from disasterlens.utils.config import load_yaml

CHECKPOINT_KEYS = ("model1", "model2a", "model2b")


def missing_files(root: Path, rel_paths: Sequence[str]) -> list[str]:
    """Repo-relative paths (POSIX) that do not exist under `root`."""
    return [Path(p).as_posix() for p in rel_paths if not (root / p).is_file()]


def checkpoint_paths(pipeline_cfg: dict) -> list[str]:
    """Checkpoint paths of the three models in a pipeline config."""
    return [pipeline_cfg[k] for k in CHECKPOINT_KEYS if pipeline_cfg.get(k)]


def fetch_from_hub(repo_id: str, root: Path, rel_paths: Sequence[str], demo_dir: str | None = None) -> list[str]:
    """Download missing files (same relative paths) and, if absent, the demo folder. Returns what was fetched."""
    # only needed for the local backend
    from huggingface_hub import hf_hub_download, list_repo_files

    fetched = []
    for rel in missing_files(root, rel_paths):
        hf_hub_download(repo_id, rel, local_dir=root)
        fetched.append(rel)
    if demo_dir and not (root / demo_dir).is_dir():
        prefix = Path(demo_dir).as_posix().rstrip("/") + "/"
        for rel in (f for f in list_repo_files(repo_id) if f.startswith(prefix)):
            hf_hub_download(repo_id, rel, local_dir=root)
            fetched.append(rel)
    return fetched


class LocalClient:
    """Runs the Predictor in this process. Methods and return values match ApiClient; errors are ApiError."""

    def __init__(self, pipeline_config: str | Path, device: str | None = None,
                 max_file_mb: float | None = None, predictor_factory: Callable | None = None) -> None:
        if predictor_factory is None:
            # torch import only when actually used
            from disasterlens.pipeline.predict import Predictor

            predictor_factory = Predictor
        try:
            self.predictor = predictor_factory(pipeline_config, device=device)
        except Exception as e:  # missing or broken checkpoints: show the reason in the dashboard
            raise ApiError(f"could not load the models ({type(e).__name__}: {e})") from e
        api_cfg = load_yaml(pipeline_config).get("api") or {}
        self.max_bytes = int(float(max_file_mb or api_cfg.get("max_file_mb", 10)) * 2**20)
        self._lock = threading.Lock()  # one prediction at a time: sessions share the models and the CPU

    def _image(self, name: str, data: bytes):
        from disasterlens.pipeline.predict import load_image

        if len(data) > self.max_bytes:
            raise ApiError(f"{name} is larger than {self.max_bytes // 2**20} MB")
        try:
            return load_image(data)
        except Exception as e:
            raise ApiError(f"{name} is not a readable image") from e

    def health(self) -> dict:
        """Same shape as GET /health."""
        p = self.predictor
        return {"status": "ok", "device": str(p.device), "models": p.model_names()}

    def priority_config(self) -> dict:
        """Same shape as GET /config/priority."""
        return {**self.predictor.priority_cfg, "informative_threshold": self.predictor.threshold}

    def predict(self, name: str, data: bytes, gradcam: bool = True) -> dict:
        """One image (with Grad-CAM by default), like POST /predict."""
        img = self._image(name, data)
        with self._lock:
            return self.predictor.predict(img, Path(name).stem, with_gradcam=gradcam)

    def predict_batch(self, files: Sequence[tuple[str, bytes]], chunk: int = 50) -> dict:
        """All images in one call (no HTTP size limit here); results sorted by priority like the API."""
        images = [self._image(n, d) for n, d in files]
        with self._lock:
            out = self.predictor.predict_batch(images, [Path(n).stem for n, _ in files], with_gradcam=False)
        out["results"] = sorted(out["results"], key=lambda r: -r["priority"])
        return out
