"""Evaluate a checkpoint on a split and save metrics + per-image predictions.

    python -m disasterlens.models.evaluate --checkpoint models/informative/<run>/best.pt --split test
        [--csv PATH] [--split-col lodo_split] [--image-root PATH] [--out-dir DIR] [--limit N]

Writes to <reports_dir>/<run>/eval_<split>/ (or --out-dir): metrics.json, confusion_matrix.png,
classification_report.txt, predictions.csv (image_id, true, pred, confidence, prob_<class>...).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from disasterlens.data.dataset import CrisisImageDataset, make_loader
from disasterlens.data.transforms import build_transforms
from disasterlens.models.factory import load_checkpoint
from disasterlens.models.metrics import (
    classification_report_text,
    compute_metrics,
    plot_confusion_matrix,
)
from disasterlens.models.train import predict
from disasterlens.utils.device import get_device
from disasterlens.utils.runlog import git_commit, write_json


def predictions_frame(image_ids: list[str], ev: dict, labels: list[str]) -> pd.DataFrame:
    """Per-image predictions table used later for error analysis."""
    df = pd.DataFrame({
        "image_id": image_ids,
        "true": [labels[i] for i in ev["y_true"]],
        "pred": [labels[i] for i in ev["y_pred"]],
        "confidence": ev["probs"].max(axis=1).round(6),
    })
    for i, lab in enumerate(labels):
        df[f"prob_{lab}"] = ev["probs"][:, i].round(6)
    return df


SUBSETS = {
    "labels_agree": ("labels_agree", True),   # text and image annotators agree (Ofli et al. setup)
    "no_train_duplicates": ("dup_in_train", False),  # exclude exact copies of training images
}


def subset_metrics(rows: pd.DataFrame, ev: dict, labels: list[str]) -> dict:
    """Headline metrics on CSV-defined subsets (only those whose column exists)."""
    out = {}
    for name, (col, keep) in SUBSETS.items():
        if col not in rows.columns:
            continue
        mask = (rows[col].astype(str).str.lower() == str(keep).lower()).to_numpy()
        if mask.sum() == 0:
            continue
        sm = compute_metrics(ev["y_true"][mask], ev["y_pred"][mask], labels)
        out[name] = {k: sm[k] for k in ("n", "macro_f1", "weighted_f1", "accuracy")}
        out[name]["per_class_recall"] = {c: v["recall"] for c, v in sm["per_class"].items()}
    return out


def default_out_dir(checkpoint: Path, ckpt: dict, split: str) -> Path:
    """<reports_dir>/<run_name>/eval_<split>, falling back to the checkpoint folder name."""
    cfg = ckpt.get("config", {})
    run = cfg.get("run_name") or checkpoint.parent.name
    return Path(cfg.get("reports_dir", "reports/runs")) / run / f"eval_{split}"


def evaluate(checkpoint: str | Path, split: str = "test", csv: str | None = None,
             split_col: str | None = None, image_root: str | None = None,
             out_dir: str | Path | None = None, limit: int | None = None, device: str = "auto",
             batch_size: int = 64, num_workers: int = 2, tta: bool = False) -> dict:
    """Evaluate `checkpoint` on one split; returns the metrics dict (also written to disk)."""
    dev = get_device(device)
    model, ckpt = load_checkpoint(checkpoint, dev)
    cfg, labels = ckpt.get("config", {}), ckpt["label_map"]["labels"]
    tf = build_transforms(ckpt["img_size"], False, ckpt["mean"], ckpt["std"])
    ds = CrisisImageDataset(csv or cfg["csv"], split, tf,
                            image_root=image_root or cfg.get("image_root"), limit=limit,
                            split_col=split_col or cfg.get("split_col", "split"),
                            num_classes=len(labels))
    ev = predict(model, make_loader(ds, batch_size, False, num_workers), dev,
                 amp=dev.type == "cuda", desc=f"eval {split}", tta=tta)
    m = compute_metrics(ev["y_true"], ev["y_pred"], labels)
    m["subsets"] = subset_metrics(ds.df, ev, labels)
    m.update({"split": split, "tta": tta, "checkpoint": str(checkpoint), "git_commit": git_commit()})

    out = Path(out_dir) if out_dir else default_out_dir(Path(checkpoint), ckpt, split)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", m)
    plot_confusion_matrix(m["confusion_matrix"], labels, out / "confusion_matrix.png",
                          title=f"{cfg.get('task', '')} / {ckpt['backbone']} ({split})")
    (out / "classification_report.txt").write_text(
        classification_report_text(ev["y_true"], ev["y_pred"], labels), encoding="utf-8")
    predictions_frame(ds.image_ids, ev, labels).to_csv(out / "predictions.csv", index=False)
    print(f"{split}: macro-F1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} n={m['n']} -> {out}")
    for name, pc in m["per_class"].items():
        print(f"  {name:30s} P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} "
              f"n={pc['support']}")
    for name, sm in m["subsets"].items():
        print(f"  subset {name}: n={sm['n']} macro-F1={sm['macro_f1']:.4f} "
              f"weighted-F1={sm['weighted_f1']:.4f}")
    return {**m, "out_dir": str(out)}


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Evaluate a DisasterLens checkpoint.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--split-col", default=None)
    ap.add_argument("--image-root", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--tta", action="store_true", help="average with horizontal flip")
    a = ap.parse_args()
    evaluate(a.checkpoint, a.split, a.csv, a.split_col, a.image_root, a.out_dir, a.limit,
             a.device, a.batch_size, a.num_workers, a.tta)


if __name__ == "__main__":
    main()
