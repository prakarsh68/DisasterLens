"""CLIP zero-shot baseline: classify images from text prompts alone (no training).

    python -m disasterlens.models.clip_baseline --task humanitarian --split test
        [--model 1 | --all-models] [--config configs/clip_baseline.yaml] [--limit N] [--device auto]

Each class gets one text embedding: the mean of the normalised embeddings of every
template x description in `configs/clip_baseline.yaml`, re-normalised. Images are scored by cosine
similarity x logit_scale, softmax over classes. Writes the same artefacts as `evaluate.py`
(metrics.json, confusion_matrix.png, classification_report.txt, predictions.csv) and updates
`reports/clip_vs_finetuned.csv` with this run plus the selected fine-tuned model on the same split.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from disasterlens.data.dataset import CrisisImageDataset, make_loader
from disasterlens.models.evaluate import predictions_frame, subset_metrics
from disasterlens.models.metrics import (
    classification_report_text,
    compute_metrics,
    plot_confusion_matrix,
)
from disasterlens.utils.config import load_yaml
from disasterlens.utils.device import get_device
from disasterlens.utils.runlog import git_commit, write_json

KEY_COLS = ["task", "split", "method", "model"]


def class_prompts(templates: Sequence[str], classes: dict[str, list[str]],
                  labels: Sequence[str]) -> list[list[str]]:
    """Prompt list per label, in label-map order. Raises if config classes != label map labels."""
    if set(classes) != set(labels):
        raise KeyError(f"prompt classes {sorted(classes)} must equal label map labels {sorted(labels)}")
    return [[t.format(d) for t in templates for d in classes[lab]] for lab in labels]


@torch.inference_mode()
def text_classifier(encode_text: Callable[[torch.Tensor], torch.Tensor],
                    tokenize: Callable[[list[str]], torch.Tensor],
                    prompts: list[list[str]], device: torch.device) -> torch.Tensor:
    """(num_classes, dim) matrix of normalised, prompt-averaged class embeddings."""
    rows = []
    for plist in prompts:
        e = encode_text(tokenize(plist).to(device)).float()
        e = e / e.norm(dim=-1, keepdim=True)
        m = e.mean(dim=0)
        rows.append(m / m.norm())
    return torch.stack(rows)


def zero_shot_probs(image_features: torch.Tensor, text_features: torch.Tensor,
                    logit_scale: float = 100.0) -> torch.Tensor:
    """Softmax over classes of scaled cosine similarity."""
    img = image_features.float()
    img = img / img.norm(dim=-1, keepdim=True)
    return torch.softmax(logit_scale * img @ text_features.T, dim=-1)


@torch.inference_mode()
def predict_loader(encode_image: Callable[[torch.Tensor], torch.Tensor], loader,
                   text_features: torch.Tensor, device: torch.device, logit_scale: float) -> dict:
    """Run zero-shot classification over `loader`; returns y_true, y_pred, probs (numpy)."""
    ys, probs = [], []
    for x, y in tqdm(loader, desc="zero-shot", leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            f = encode_image(x.to(device, non_blocking=True))
        probs.append(zero_shot_probs(f, text_features, logit_scale).cpu())
        ys.append(torch.as_tensor(y))
    p = torch.cat(probs).numpy()
    return {"y_true": torch.cat(ys).numpy(), "y_pred": p.argmax(1), "probs": p}


def load_clip(name: str, pretrained: str, device: torch.device):
    """open_clip model (eval, on device), eval preprocess transform and tokenizer."""
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    return model.to(device).eval(), preprocess, open_clip.get_tokenizer(name)


def comparison_row(task: str, split: str, method: str, model: str, m: dict, source: str) -> dict:
    """One row of clip_vs_finetuned.csv from a metrics dict."""
    row = {"task": task, "split": split, "method": method, "model": model, "n": m["n"],
           "macro_f1": round(m["macro_f1"], 4), "accuracy": round(m["accuracy"], 4),
           "weighted_f1": round(m["weighted_f1"], 4), "source": source}
    row.update({f"recall_{k}": round(v["recall"], 4) for k, v in m["per_class"].items()})
    return row


def finetuned_row(task_cfg: dict, cfg: dict, split: str, task: str) -> dict | None:
    """Row for the fine-tuned checkpoint the pipeline uses, from its saved eval metrics (if any)."""
    ckpt = Path(load_yaml(cfg["pipeline_config"])[task_cfg["pipeline_key"]])
    path = Path(cfg.get("runs_dir", "reports/runs")) / ckpt.parent.name / f"eval_{split}" / "metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text(encoding="utf-8"))
    return comparison_row(task, split, "finetuned", ckpt.parent.name, m, str(path))


def update_csv(path: Path, rows: list[dict]) -> pd.DataFrame:
    """Upsert rows into the comparison CSV, keyed on task/split/method/model."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(KEY_COLS).index.isin(new.set_index(KEY_COLS).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["task", "split", "macro_f1"], ascending=[True, True, False])
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def run(task: str, split: str, cfg: dict, model_idx: int, device: torch.device,
        limit: int | None = None, loader_fn=load_clip) -> dict:
    """Zero-shot evaluation of one CLIP model on one task/split; writes artefacts, returns metrics."""
    tcfg = cfg["tasks"][task]
    mcfg = cfg["models"][model_idx]
    labels = load_yaml(tcfg["label_map"])["labels"]
    prompts = class_prompts(cfg["templates"], tcfg["classes"], labels)
    model, preprocess, tokenizer = loader_fn(mcfg["name"], mcfg["pretrained"], device)
    text = text_classifier(model.encode_text, tokenizer, prompts, device)
    ds = CrisisImageDataset(tcfg["csv"], split, preprocess, image_root=tcfg.get("image_root"),
                            limit=limit, num_classes=len(labels))
    ev = predict_loader(model.encode_image,
                        make_loader(ds, int(cfg.get("batch_size", 64)), False,
                                    int(cfg.get("num_workers", 2))),
                        text, device, float(cfg.get("logit_scale", 100.0)))
    tag = f"{mcfg['name']}_{mcfg['pretrained']}"
    m = compute_metrics(ev["y_true"], ev["y_pred"], labels)
    m["subsets"] = subset_metrics(ds.df, ev, labels)
    m.update({"split": split, "task": task, "model": tag, "n_prompts_per_class":
              [len(p) for p in prompts], "git_commit": git_commit()})
    out = Path(cfg["out_dir"]) / f"{task}_{tag}_{split}"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", m)
    plot_confusion_matrix(m["confusion_matrix"], labels, out / "confusion_matrix.png",
                          title=f"{task} / CLIP zero-shot {tag} ({split})")
    (out / "classification_report.txt").write_text(
        classification_report_text(ev["y_true"], ev["y_pred"], labels), encoding="utf-8")
    predictions_frame(ds.image_ids, ev, labels).to_csv(out / "predictions.csv", index=False)
    if not limit:  # never mix smoke-test numbers into the comparison table
        rows = [comparison_row(task, split, "clip_zero_shot", tag, m, str(out / "metrics.json"))]
        ft = finetuned_row(tcfg, cfg, split, task)
        rows += [ft] if ft else []
        update_csv(Path(cfg["comparison_csv"]), rows)
    print(f"{task} {split} CLIP zero-shot {tag}: macro-F1={m['macro_f1']:.4f} "
          f"acc={m['accuracy']:.4f} n={m['n']} -> {out}")
    for name, pc in m["per_class"].items():
        print(f"  {name:30s} P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f}")
    return {**m, "out_dir": str(out), "probs": np.asarray(ev["probs"])}


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", nargs="+", required=True, choices=["informative", "humanitarian", "damage"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--config", default="configs/clip_baseline.yaml")
    ap.add_argument("--model", type=int, default=None, help="index into `models` (default: default_model)")
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    device = get_device(a.device)
    idxs = range(len(cfg["models"])) if a.all_models else \
        [a.model if a.model is not None else int(cfg.get("default_model", 0))]
    for i in idxs:
        for task in a.task:
            run(task, a.split, cfg, i, device, a.limit)


if __name__ == "__main__":
    main()
