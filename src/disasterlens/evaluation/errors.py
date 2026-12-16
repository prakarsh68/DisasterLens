"""Error analysis: the most confident mistakes of each model, with Grad-CAM for the predicted class.

Reads each selected model's test predictions (reports/runs/<run>/eval_<split>/predictions.csv,
written by `models.evaluate`) and writes reports/errors/<task>/NN_<image_id>.png (original | Grad-CAM)
plus reports/errors/<task>/index.md and reports/errors/index.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw

from disasterlens.dashboard.views import blur_boxes, detect_faces, fit, scale_boxes
from disasterlens.pipeline.gradcam import compute_cam, overlay
from disasterlens.pipeline.predict import LoadedModel, load_image, load_model
from disasterlens.utils.paths import remap_image_path


def top_mistakes(preds: pd.DataFrame, k: int) -> pd.DataFrame:
    """The k wrong predictions with the highest confidence (ties broken by image_id)."""
    wrong = preds[preds["true"] != preds["pred"]]
    return wrong.sort_values(["confidence", "image_id"], ascending=[False, True]).head(k)


def panel(img: Image.Image, cam_img: Image.Image, max_side: int, caption: str) -> Image.Image:
    """Original and Grad-CAM side by side with a one-line caption strip."""
    a, b = fit(img, max_side), fit(cam_img, max_side).resize(fit(img, max_side).size)
    strip = 22
    out = Image.new("RGB", (a.width * 2 + 6, a.height + strip), "white")
    out.paste(a, (0, strip))
    out.paste(b, (a.width + 6, strip))
    ImageDraw.Draw(out).text((4, 4), caption, fill="black")
    return out


def maybe_blur(img: Image.Image, shown: Image.Image, face_cfg: dict | None) -> Image.Image:
    """Blur faces in `shown` (a resized copy or overlay of `img`) using boxes found on `img`."""
    if not face_cfg:
        return shown
    return blur_boxes(shown, scale_boxes(detect_faces(img, face_cfg), img.size, shown.size), face_cfg)


def explain(lm: LoadedModel, img: Image.Image, label: str, device: torch.device,
            max_side: int) -> Image.Image:
    """Grad-CAM overlay for `label` on `img`."""
    x = lm.transform(img).unsqueeze(0).to(device)
    with torch.enable_grad():
        cam = compute_cam(lm.model, lm.backbone, x, lm.labels.index(label))
    return overlay(img, cam, lm.img_size, max_side=max_side)


def task_errors(task: str, checkpoint: str | Path, preds_csv: Path, data_csv: str | Path,
                image_root: str | None, out_dir: Path, k: int, max_side: int, device: torch.device,
                face_cfg: dict | None) -> pd.DataFrame:
    """Write the top-k confident mistakes of one model; returns the table used for index.md."""
    preds = pd.read_csv(preds_csv, dtype={"image_id": str})
    paths = pd.read_csv(data_csv, dtype={"image_id": str}).drop_duplicates("image_id") \
        .set_index("image_id")["image_path"]
    top = top_mistakes(preds, k).reset_index(drop=True)
    lm = load_model(checkpoint, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):  # regenerate cleanly
        old.unlink()
    files = []
    for i, r in top.iterrows():
        img = load_image(remap_image_path(paths[r["image_id"]], image_root))
        cam_img = explain(lm, img, r["pred"], device, max_side)
        shown = maybe_blur(img, fit(img, max_side), face_cfg)
        cam_shown = maybe_blur(img, cam_img, face_cfg)
        name = f"{i + 1:02d}_{r['image_id']}.png"
        caption = f"true: {r['true']}  |  pred: {r['pred']} ({r['confidence']:.2f})  |  Grad-CAM: pred"
        panel(shown, cam_shown, max_side, caption).save(out_dir / name)
        files.append(name)
    top["file"] = files
    lines = [f"# {task}: top {len(top)} most confident mistakes", "",
             f"Model `{Path(checkpoint).parent.name}`; predictions `{preds_csv}`. Each image: original | "
             "Grad-CAM for the predicted class" + (" (faces blurred)." if face_cfg else "."), "",
             "| # | image_id | true | predicted | confidence | image |", "|---:|---|---|---|---:|---|"]
    lines += [f"| {i + 1} | {r.image_id} | {r.true} | {r.pred} | {r.confidence:.3f} | ![]({r.file}) |"
              for i, r in top.iterrows()]
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return top
