"""Linear-probe screen: rank pretrained backbones by frozen-feature quality (dev macro-F1).

    python -m disasterlens.models.probe --config configs/model1_informative.yaml
        [--backbones a b c] [--limit 200] [--device cuda] [--out reports/backbone_probe.csv]

For each backbone: extract pooled features (no augmentation, model's own mean/std, 224 px) for the
train and dev splits once (cached under outputs/probe_features/), fit a standardised logistic
regression on train for a small grid of C, and report the best dev macro-F1. Selection uses dev only.
Much cheaper than fine-tuning every backbone; fine-tune only the winner.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from disasterlens.data.dataset import CrisisImageDataset, make_loader
from disasterlens.data.transforms import build_transforms, resolve_mean_std
from disasterlens.models.metrics import compute_metrics
from disasterlens.utils.config import load_yaml, merge
from disasterlens.utils.device import get_device
from disasterlens.utils.seed import set_seed

DEFAULT_BACKBONES = [
    "vit_base_patch16_clip_224.openai",
    "vit_base_patch16_siglip_224.webli",
    "vit_base_patch14_dinov2.lvd142m",
    "convnext_small.fb_in22k_ft_in1k",
    "convnext_base.fb_in22k_ft_in1k",
]


def feature_model(backbone: str, img_size: int, pretrained: bool = True) -> torch.nn.Module:
    """timm model returning pooled features (num_classes=0), forced to `img_size` when supported."""
    try:
        return timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=img_size)
    except TypeError:  # CNNs do not take img_size
        return timm.create_model(backbone, pretrained=pretrained, num_classes=0)


@torch.inference_mode()
def extract(model: torch.nn.Module, loader, device: torch.device, desc: str) -> np.ndarray:
    """Pooled features for every batch in `loader`, as float32 numpy."""
    feats = []
    for x, _ in tqdm(loader, desc=desc, leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            f = model(x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
    return torch.cat(feats).numpy()


def fit_probe(xtr: np.ndarray, ytr: np.ndarray, xdv: np.ndarray, ydv: np.ndarray,
              labels: list[str], cs: tuple[float, ...] = (0.01, 0.1, 1.0)) -> dict:
    """Standardise, fit balanced logistic regression per C; return the best dev result."""
    scaler = StandardScaler().fit(xtr)
    xtr, xdv = scaler.transform(xtr), scaler.transform(xdv)
    best = {"dev_macro_f1": -1.0}
    for c in cs:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        clf.fit(xtr, ytr)
        m = compute_metrics(ydv, clf.predict(xdv), labels)
        if m["macro_f1"] > best["dev_macro_f1"]:
            best = {"dev_macro_f1": m["macro_f1"], "dev_accuracy": m["accuracy"], "C": c,
                    "dev_recall": {k: v["recall"] for k, v in m["per_class"].items()}}
    return best


def split_features(backbone: str, cfg: dict, split: str, device: torch.device,
                   cache_dir: Path, pretrained: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Features + labels for one split, loaded from cache when present; returns seconds spent."""
    tag = f"{cfg['task']}_{backbone}_{split}_{cfg.get('limit') or 'all'}".replace("/", "_")
    path = cache_dir / f"{tag}.npz"
    if path.exists():
        z = np.load(path)
        return z["x"], z["y"], 0.0
    t0 = time.time()
    model = feature_model(backbone, int(cfg["img_size"]), pretrained).to(device).eval()
    mean, std = resolve_mean_std(model)
    ds = CrisisImageDataset(cfg["csv"], split, build_transforms(int(cfg["img_size"]), False, mean, std),
                            image_root=cfg.get("image_root"), limit=cfg.get("limit"),
                            split_col=cfg.get("split_col", "split"))
    loader = make_loader(ds, int(cfg.get("eval_batch_size", 64)), False, int(cfg.get("num_workers", 2)))
    x, y = extract(model, loader, device, f"{backbone} {split}"), np.asarray(ds.labels)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, y=y)
    return x, y, time.time() - t0


def probe_one(backbone: str, cfg: dict, device: torch.device, cache_dir: Path,
              pretrained: bool = True) -> dict:
    """Probe one backbone on train -> dev; returns a result row."""
    labels = load_yaml(cfg["label_map"])["labels"]
    xtr, ytr, t1 = split_features(backbone, cfg, cfg.get("train_split", "train"), device, cache_dir,
                                  pretrained)
    xdv, ydv, t2 = split_features(backbone, cfg, cfg.get("dev_split", "dev"), device, cache_dir,
                                  pretrained)
    res = fit_probe(xtr, ytr, xdv, ydv, labels)
    params = sum(p.numel() for p in feature_model(backbone, int(cfg["img_size"]), False).parameters())
    row = {"task": cfg["task"], "backbone": backbone, "params_m": round(params / 1e6, 1),
           "feat_dim": xtr.shape[1], "probe_dev_macro_f1": round(res["dev_macro_f1"], 4),
           "probe_dev_acc": round(res["dev_accuracy"], 4), "best_C": res["C"],
           "extract_s": round(t1 + t2, 1), "n_train": len(ytr), "n_dev": len(ydv)}
    row.update({f"dev_recall_{k}": round(v, 4) for k, v in res["dev_recall"].items()})
    print(f"{backbone:45s} dev macro-F1={row['probe_dev_macro_f1']:.4f} (C={res['C']}) "
          f"extract {row['extract_s']}s")
    return row


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--base-config", default="configs/train_base.yaml")
    ap.add_argument("--backbones", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--cache-dir", default="outputs/probe_features")
    ap.add_argument("--out", default="reports/backbone_probe.csv")
    a = ap.parse_args()
    cfg = merge(load_yaml(a.base_config), load_yaml(a.config))
    cfg["limit"] = a.limit
    if a.num_workers is not None:
        cfg["num_workers"] = a.num_workers
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(a.device)
    rows = [probe_one(b, cfg, device, Path(a.cache_dir), not a.no_pretrained)
            for b in (a.backbones or DEFAULT_BACKBONES)]
    df = pd.DataFrame(rows).sort_values("probe_dev_macro_f1", ascending=False)
    out = Path(a.out)
    if out.exists():
        old = pd.read_csv(out)
        keep = ~old.set_index(["task", "backbone"]).index.isin(df.set_index(["task", "backbone"]).index)
        df = pd.concat([old[keep], df], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[df["task"] == cfg["task"]].to_string(index=False))


if __name__ == "__main__":
    main()
