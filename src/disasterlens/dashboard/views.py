"""Dashboard logic without Streamlit: filtering, colours, CSV export, thumbnails and face blurring."""

from __future__ import annotations

import base64
import hashlib
import io
import urllib.request
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from disasterlens.data.transforms import to_rgb

Box = tuple[int, int, int, int]  # x, y, w, h


# ----------------------------------------------------------------------------- results


def is_informative(r: dict) -> bool:
    """Whether stage 2 ran (the image passed Model 1)."""
    return r.get("humanitarian") is not None


def severity_label(r: dict, severity_categories: Iterable[str]) -> str | None:
    """Severity label, only when the image's top category uses severity (else None)."""
    if not is_informative(r) or not r.get("severity"):
        return None
    return r["severity"]["label"] if r["humanitarian"]["label"] in set(severity_categories) else None


def filter_results(results: Sequence[dict], categories: Iterable[str] | None = None,
                   severities: Iterable[str] | None = None, min_priority: int = 0,
                   show_non_informative: bool = True,
                   severity_categories: Iterable[str] = ("infrastructure_damage",)) -> list[dict]:
    """Apply the sidebar filters. Empty/None category or severity selections mean "all".

    The severity filter only restricts images whose category uses severity; the others pass.
    Non-informative images (priority 0) are kept only when `show_non_informative`.
    """
    cats, sevs = set(categories or []), set(severities or [])
    out = []
    for r in results:
        if not is_informative(r):
            if show_non_informative and min_priority <= 0:
                out.append(r)
            continue
        if cats and r["humanitarian"]["label"] not in cats:
            continue
        sev = severity_label(r, severity_categories)
        if sevs and sev is not None and sev not in sevs:
            continue
        if r["priority"] >= min_priority:
            out.append(r)
    return out


def funnel(results: Sequence[dict], severity_categories: Iterable[str],
           top_severity: str = "severe_damage") -> dict[str, int]:
    """Counts for the summary bar: uploaded -> informative -> severe, and needs review."""
    sev_cats = list(severity_categories)
    return {"uploaded": len(results),
            "informative": sum(is_informative(r) for r in results),
            "severe": sum(severity_label(r, sev_cats) == top_severity for r in results),
            "needs_review": sum(bool(r.get("needs_review")) for r in results)}


def visible_rows(total: int, shown: int | None, page: int) -> int:
    """Rows a paged list shows: `shown` if the user expanded it, else one page; never more than `total`."""
    return max(0, min(shown if shown is not None else page, total))


def results_frame(results: Sequence[dict]) -> pd.DataFrame:
    """Flat table (one row per image, no Grad-CAM) for display and CSV export."""
    rows = []
    for r in results:
        hum, sev = r.get("humanitarian") or {}, r.get("severity") or {}
        row = {"image_id": r["image_id"], "priority": r["priority"],
               "needs_review": r["needs_review"], "informative": r["informative"]["label"],
               "informative_confidence": r["informative"]["confidence"],
               "category": hum.get("label"), "category_confidence": hum.get("confidence"),
               "severity": sev.get("label"), "severity_confidence": sev.get("confidence"),
               "severity_score": sev.get("score")}
        row.update({f"p_{k}": v for k, v in (hum.get("probs") or {}).items()})
        row.update({f"p_{k}": v for k, v in (sev.get("probs") or {}).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def pretty(label: str | None) -> str:
    """'infrastructure_damage' -> 'Infrastructure damage'."""
    return label.replace("_", " ").capitalize() if label else "-"


# ----------------------------------------------------------------------------- images


def decode_b64_png(b64: str) -> Image.Image:
    """PIL image from a base64 PNG string (Grad-CAM overlays)."""
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def open_image(data: bytes) -> Image.Image:
    """RGB PIL image from uploaded bytes."""
    with Image.open(io.BytesIO(data)) as im:
        return to_rgb(im)


def fit(img: Image.Image, max_px: int) -> Image.Image:
    """Downscale (never upscale) so the longer side is at most `max_px`."""
    img = img.copy()
    img.thumbnail((max_px, max_px), Image.LANCZOS)
    return img


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_face_model(cfg: dict) -> Path:
    """Path of the YuNet ONNX model, downloading it once (verified against `model_sha256`)."""
    path = Path(cfg["model_path"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(cfg["model_url"], tmp)  # fixed https URL from config
        tmp.replace(path)
    expected = cfg.get("model_sha256")
    if expected and sha256_file(path) != expected:
        path.unlink()
        raise RuntimeError(f"{path}: SHA-256 mismatch; deleted. Check model_url / model_sha256.")
    return path


@lru_cache(maxsize=4)
def _yunet(model_path: str, score: float, nms: float):
    import cv2

    return cv2.FaceDetectorYN.create(model_path, "", (320, 320), score, nms, 5000)


def _detect_yunet(img: Image.Image, cfg: dict) -> list[Box]:
    """YuNet on a copy downscaled to `max_input_px`; boxes mapped back to `img`."""
    small = fit(img, int(cfg.get("max_input_px", 1280)))
    det = _yunet(str(ensure_face_model(cfg)), float(cfg.get("score_threshold", 0.6)),
                 float(cfg.get("nms_threshold", 0.3)))
    det.setInputSize(small.size)
    _, faces = det.detect(np.ascontiguousarray(np.asarray(small)[:, :, ::-1]))  # RGB -> BGR
    boxes = [] if faces is None else [tuple(round(float(v)) for v in f[:4]) for f in faces]
    return scale_boxes(boxes, small.size, img.size)


def _detect_haar(img: Image.Image, cfg: dict) -> list[Box]:
    """Frontal faces via an OpenCV Haar cascade (fallback; no download needed)."""
    import cv2

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + cfg["cascade"])
    if cascade.empty():
        raise RuntimeError(f"OpenCV cascade {cfg['cascade']!r} not found (needs opencv < 5)")
    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    side = max(1, int(min(img.size) * float(cfg.get("min_size_frac", 0.03))))
    faces = cascade.detectMultiScale(gray, scaleFactor=float(cfg.get("scale_factor", 1.1)),
                                     minNeighbors=int(cfg.get("min_neighbors", 5)),
                                     minSize=(side, side))
    return [tuple(int(v) for v in f) for f in faces]


def detect_faces(img: Image.Image, cfg: dict) -> list[Box]:
    """Face boxes (x, y, w, h) with the detector named in `cfg['detector']` (yunet | haar)."""
    kind = cfg.get("detector", "yunet")
    if kind not in ("yunet", "haar"):
        raise ValueError(f"unknown face detector {kind!r} (use yunet or haar)")
    return _detect_yunet(img.convert("RGB"), cfg) if kind == "yunet" else _detect_haar(img, cfg)


def scale_boxes(boxes: Sequence[Box], src: tuple[int, int], dst: tuple[int, int]) -> list[Box]:
    """Map boxes found on an image of size `src` onto the same image resized to `dst`."""
    sx, sy = dst[0] / src[0], dst[1] / src[1]
    return [(round(x * sx), round(y * sy), max(1, round(w * sx)), max(1, round(h * sy)))
            for x, y, w, h in boxes]


def blur_boxes(img: Image.Image, boxes: Sequence[Box], cfg: dict) -> Image.Image:
    """Gaussian-blur each (padded) box; returns a new image."""
    out = img.copy()
    pad, rad = float(cfg.get("pad_frac", 0.15)), float(cfg.get("blur_radius_frac", 0.25))
    for x, y, w, h in boxes:
        px, py = int(w * pad), int(h * pad)
        box = (max(0, x - px), max(0, y - py), min(img.width, x + w + px), min(img.height, y + h + py))
        region = out.crop(box).filter(ImageFilter.GaussianBlur(max(2.0, rad * max(w, h))))
        out.paste(region, box[:2])
    return out


def to_png_bytes(img: Image.Image) -> bytes:
    """PNG-encode a PIL image."""
    return to_image_bytes(img, "PNG")


def to_image_bytes(img: Image.Image, fmt: str = "PNG", quality: int = 85) -> bytes:
    """Encode a PIL image as PNG or JPEG (JPEG drops alpha; `quality` applies to JPEG only)."""
    buf = io.BytesIO()
    if fmt.upper() in ("JPEG", "JPG"):
        img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    else:
        img.save(buf, format=fmt.upper())
    return buf.getvalue()


def data_uri(data: bytes, mime: str) -> str:
    """Inline `data:` URI for an <img> tag."""
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def thumbnail_bytes(data: bytes, max_px: int, blur: bool, face_cfg: dict, fmt: str = "PNG",
                    quality: int = 85) -> bytes:
    """Thumbnail of uploaded bytes (PNG or JPEG), faces blurred when `blur` (detected on the full image)."""
    img = open_image(data)
    small = fit(img, max_px)
    if blur:
        small = blur_boxes(small, scale_boxes(detect_faces(img, face_cfg), img.size, small.size),
                           face_cfg)
    return to_image_bytes(small, fmt, quality)


def priority_band(priority: float, bands: Sequence[dict]) -> int:
    """Index of the first band (checked top down) whose `min` the priority reaches.
    The last band catches everything; bands must be ordered by descending `min`."""
    for i, b in enumerate(bands):
        if priority >= float(b["min"]):
            return i
    return len(bands) - 1


def group_by_band(results: Sequence[dict], bands: Sequence[dict]) -> list[tuple[int, list[dict]]]:
    """Results split into priority bands, in band order, keeping input order; empty bands left out."""
    groups: dict[int, list[dict]] = {}
    for r in results:
        groups.setdefault(priority_band(r["priority"], bands), []).append(r)
    return [(i, groups[i]) for i in sorted(groups)]


def band_range(bands: Sequence[dict], i: int, top: int = 100) -> tuple[int, int]:
    """Inclusive priority range of band `i` (upper end = next band's min - 1, or `top`)."""
    hi = top if i == 0 else int(bands[i - 1]["min"]) - 1
    return int(bands[i]["min"]), hi
