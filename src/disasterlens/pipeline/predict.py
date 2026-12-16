"""Three-stage predictor: Model 1 (informative) -> Model 2A (category) + Model 2B (severity) -> priority.

    python -m disasterlens.pipeline.predict path/to/img_or_folder [--out results.json] [--gradcam]

Output contract: docs/PROJECT_SPEC.md (M4). Works on CPU; uses CUDA automatically when available.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from disasterlens.data.transforms import build_transforms, to_rgb
from disasterlens.models.factory import load_checkpoint
from disasterlens.pipeline.gradcam import compute_cam, overlay, to_base64_png
from disasterlens.pipeline.priority import needs_review, priority_score, severity_score
from disasterlens.utils.config import load_yaml
from disasterlens.utils.device import get_device

ImageInput = Image.Image | bytes | str | Path


@dataclass
class LoadedModel:
    """A checkpoint ready for inference, with its own preprocessing."""

    model: torch.nn.Module
    labels: list[str]
    backbone: str
    img_size: int
    transform: object
    run_name: str


def load_model(path: str | Path, device: torch.device) -> LoadedModel:
    """Load a checkpoint and the eval transform built from its img_size/mean/std."""
    model, ckpt = load_checkpoint(path, device)
    run = ckpt.get("config", {}).get("run_name") or Path(path).parent.name
    tf = build_transforms(ckpt["img_size"], False, ckpt["mean"], ckpt["std"])
    return LoadedModel(model, list(ckpt["label_map"]["labels"]), ckpt["backbone"],
                       int(ckpt["img_size"]), tf, run)


def load_image(image: ImageInput) -> Image.Image:
    """PIL image (RGB, transparency composited on white) from a PIL image, bytes or a path."""
    if isinstance(image, Image.Image):
        return to_rgb(image)
    src = io.BytesIO(image) if isinstance(image, bytes) else Path(image)
    with Image.open(src) as im:
        return to_rgb(im)


def _r(x: float) -> float:
    return round(float(x), 4)


class Predictor:
    """Loads the three models once (from configs/pipeline.yaml) and scores images."""

    def __init__(self, config_path: str | Path = "configs/pipeline.yaml",
                 device: str | None = None) -> None:
        self.cfg = load_yaml(config_path)
        self.device = get_device(device or self.cfg.get("device", "auto"))
        self.priority_cfg = load_yaml(self.cfg["priority_config"])
        self.m1 = load_model(self.cfg["model1"], self.device)
        self.m2a = load_model(self.cfg["model2a"], self.device)
        self.m2b = load_model(self.cfg["model2b"], self.device) if self.cfg.get("model2b") else None
        self.threshold = float(self.cfg.get("informative_threshold", 0.5))
        self.inf_label = self.cfg.get("informative_label", "informative")
        if self.inf_label not in self.m1.labels or len(self.m1.labels) != 2:
            raise ValueError(f"Model 1 must be binary with label {self.inf_label!r}: {self.m1.labels}")
        self.not_inf_label = next(lab for lab in self.m1.labels if lab != self.inf_label)
        self.gradcam_targets = set((self.cfg.get("gradcam") or {}).get("targets", []))
        self.gradcam_enabled = bool((self.cfg.get("gradcam") or {}).get("enabled", True))
        self.gradcam_max_side = (self.cfg.get("gradcam") or {}).get("max_side")

    def model_names(self) -> dict[str, str | None]:
        """Run name of each loaded model (for /health)."""
        return {"model1": self.m1.run_name, "model2a": self.m2a.run_name,
                "model2b": self.m2b.run_name if self.m2b else None}

    def _tensor(self, lm: LoadedModel, img: Image.Image) -> torch.Tensor:
        return lm.transform(img).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def _probs(self, lm: LoadedModel, img: Image.Image) -> dict[str, float]:
        p = torch.softmax(lm.model(self._tensor(lm, img)).float(), dim=1)[0].cpu().tolist()
        return dict(zip(lm.labels, p, strict=True))

    def _head(self, probs: dict[str, float]) -> dict:
        label = max(probs, key=probs.get)
        return {"label": label, "confidence": _r(probs[label]),
                "probs": {k: _r(v) for k, v in probs.items()}}

    def _gradcam(self, lm: LoadedModel, img: Image.Image, label: str) -> str:
        with torch.enable_grad():
            cam = compute_cam(lm.model, lm.backbone, self._tensor(lm, img), lm.labels.index(label))
        return to_base64_png(overlay(img, cam, lm.img_size, max_side=self.gradcam_max_side))

    def predict(self, image: ImageInput, image_id: str | None = None,
                with_gradcam: bool = True) -> dict:
        """Score one image; see the output contract in docs/PROJECT_SPEC.md (M4)."""
        if image_id is None:
            image_id = Path(image).stem if isinstance(image, str | Path) else "image"
        img = load_image(image)
        p_inf = self._probs(self.m1, img)[self.inf_label]
        informative = p_inf >= self.threshold
        out = {"image_id": image_id,
               "informative": {"label": self.inf_label if informative else self.not_inf_label,
                               "confidence": _r(p_inf if informative else 1.0 - p_inf)},
               "humanitarian": None, "severity": None, "priority": 0,
               "needs_review": False, "gradcam": None}
        if not informative:
            return out
        hum = self._head(self._probs(self.m2a, img))
        sev = self._head(self._probs(self.m2b, img)) if self.m2b else None
        if sev is not None:
            sev["score"] = _r(severity_score(sev["probs"], self.priority_cfg))
        out.update(
            humanitarian=hum, severity=sev,
            priority=priority_score(hum["probs"], sev["probs"] if sev else None, p_inf,
                                    self.priority_cfg),
            needs_review=needs_review(p_inf, hum["label"], hum["confidence"],
                                      sev["confidence"] if sev else None, self.priority_cfg))
        if with_gradcam and self.gradcam_enabled:
            cams = {}
            if "model2a" in self.gradcam_targets:
                cams["humanitarian"] = self._gradcam(self.m2a, img, hum["label"])
            if "model2b" in self.gradcam_targets and sev is not None:
                cams["severity"] = self._gradcam(self.m2b, img, sev["label"])
            out["gradcam"] = cams
        return out

    def predict_batch(self, images: Sequence[ImageInput], image_ids: Sequence[str] | None = None,
                      with_gradcam: bool = False) -> dict:
        """Score many images; results sorted by priority (desc, stable) plus a summary."""
        ids = list(image_ids) if image_ids is not None else [None] * len(images)
        results = [self.predict(im, i, with_gradcam) for im, i in zip(images, ids, strict=True)]
        results.sort(key=lambda r: -r["priority"])
        return {"results": results, "summary": summarize(results, self.priority_cfg)}


def summarize(results: Iterable[dict], priority_cfg: dict) -> dict:
    """Batch counts. `by_severity` counts only images whose top category uses severity."""
    results = list(results)
    inf = [r for r in results if r["humanitarian"] is not None]
    sev_cats = set(priority_cfg.get("severity_categories", []))
    return {
        "total": len(results),
        "informative": len(inf),
        "not_informative": len(results) - len(inf),
        "by_category": dict(Counter(r["humanitarian"]["label"] for r in inf)),
        "by_severity": dict(Counter(r["severity"]["label"] for r in inf
                                    if r["severity"] and r["humanitarian"]["label"] in sev_cats)),
        "needs_review": sum(bool(r["needs_review"]) for r in results),
    }


def list_images(path: str | Path, extensions: Sequence[str]) -> list[Path]:
    """One file, or all files in a folder (sorted, non-recursive) with an image extension."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    exts = {e.lower() for e in extensions}
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in exts)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="DisasterLens triage for an image or a folder.")
    ap.add_argument("path")
    ap.add_argument("--out", default=None, help="write JSON here (default: stdout)")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--gradcam", action="store_true", help="include base64 Grad-CAM overlays")
    a = ap.parse_args()
    pred = Predictor(a.config, a.device)
    files = list_images(a.path, pred.cfg.get("image_extensions", [".jpg", ".jpeg", ".png"]))
    if not files:
        raise SystemExit(f"no images found in {a.path}")
    out = pred.predict_batch(files, [f.stem for f in files], with_gradcam=a.gradcam)
    text = json.dumps(out, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"{len(files)} images -> {a.out}; summary: {json.dumps(out['summary'])}")
    else:
        print(text)


if __name__ == "__main__":
    main()
