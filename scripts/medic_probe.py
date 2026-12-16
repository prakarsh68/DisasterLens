"""Frozen-feature check: does adding MEDIC training images help Models 1 and 2A?

    python scripts/medic_probe.py [--tasks informative humanitarian] [--device auto]

For each task, fits the linear probe from `disasterlens.models.probe` (CLIP ViT-B/16 features,
standardised balanced logistic regression, best C on dev) twice:
  * CrisisMMD train only (features from the probe cache, extracted if missing);
  * CrisisMMD train + MEDIC train rows of data/processed/combined/<task>.csv.
Both are scored on the same CrisisMMD dev split. MEDIC features are extracted once for all MEDIC
informative-task rows (the humanitarian rows are a subset) and cached by image_id.
Writes reports/medic_probe.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from disasterlens.data.dataset import CrisisImageDataset, make_loader
from disasterlens.data.transforms import build_transforms, resolve_mean_std
from disasterlens.models.probe import extract, feature_model, fit_probe, split_features
from disasterlens.utils.config import load_yaml, merge
from disasterlens.utils.device import get_device
from disasterlens.utils.seed import set_seed

TASK_CONFIGS = {"informative": ("configs/model1_informative.yaml", "configs/model1_informative_medic.yaml"),
                "humanitarian": ("configs/model2a_humanitarian.yaml",
                                 "configs/model2a_humanitarian_medic.yaml")}


def medic_train_rows(csv: str | Path) -> pd.DataFrame:
    """MEDIC rows of the training split of a combined CSV."""
    df = pd.read_csv(csv, low_memory=False)
    return df[(df["split"] == "train") & (df["source"] != "crisismmd")].reset_index(drop=True)


def medic_features(rows: pd.DataFrame, cfg: dict, device, cache: Path) -> pd.DataFrame:
    """Features for `rows` indexed by image_id, cached in `cache` (.npz with ids and x)."""
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        feats = pd.DataFrame(z["x"], index=z["ids"])
        if set(rows["image_id"]) <= set(feats.index):
            return feats
    model = feature_model(cfg["backbone"], int(cfg["img_size"])).to(device).eval()
    mean, std = resolve_mean_std(model)
    ds = CrisisImageDataset(rows, "train", build_transforms(int(cfg["img_size"]), False, mean, std),
                            image_root=cfg.get("image_root"))
    loader = make_loader(ds, int(cfg.get("eval_batch_size", 64)), False, int(cfg.get("num_workers", 4)))
    x = extract(model, loader, device, "medic train")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=rows["image_id"].to_numpy(dtype=str), x=x)
    return pd.DataFrame(x, index=rows["image_id"].to_numpy(dtype=str))


def probe_task(task: str, device, cache_dir: Path, feats: pd.DataFrame | None) -> tuple[list[dict], pd.DataFrame]:
    """Probe one task with and without MEDIC; returns result rows and the (possibly new) MEDIC features."""
    base_cfg, medic_cfg = (merge(load_yaml("configs/train_base.yaml"), load_yaml(c)) for c in TASK_CONFIGS[task])
    for c in (base_cfg, medic_cfg):
        c["backbone"] = c["default_backbone"]
        c["limit"] = None
    labels = load_yaml(base_cfg["label_map"])["labels"]
    xtr, ytr, _ = split_features(base_cfg["backbone"], base_cfg, "train", device, cache_dir, True)
    xdv, ydv, _ = split_features(base_cfg["backbone"], base_cfg, "dev", device, cache_dir, True)
    rows = medic_train_rows(medic_cfg["csv"])
    if feats is None or not set(rows["image_id"]) <= set(feats.index):
        feats = medic_features(rows, medic_cfg, device, cache_dir / f"medic_{task}_{base_cfg['backbone']}.npz")
    xm, ym = feats.loc[rows["image_id"].astype(str)].to_numpy(np.float32), rows["label_id"].to_numpy()
    out = []
    for name, (x, y) in {"crisismmd": (xtr, ytr),
                         "crisismmd+medic": (np.concatenate([xtr, xm]), np.concatenate([ytr, ym]))}.items():
        res = fit_probe(x, y, xdv, ydv, labels)
        row = {"task": task, "train_data": name, "n_train": len(y), "n_dev": len(ydv),
               "probe_dev_macro_f1": round(res["dev_macro_f1"], 4),
               "probe_dev_acc": round(res["dev_accuracy"], 4), "best_C": res["C"]}
        row.update({f"dev_recall_{k}": round(v, 4) for k, v in res["dev_recall"].items()})
        print(f"{task:13s} {name:16s} n={len(y):6d} dev macro-F1={row['probe_dev_macro_f1']:.4f} "
              f"acc={row['probe_dev_acc']:.4f} (C={res['C']})")
        out.append(row)
    return out, feats


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="*", default=list(TASK_CONFIGS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cache-dir", default="outputs/probe_features")
    ap.add_argument("--out", default="reports/medic_probe.csv")
    a = ap.parse_args()
    set_seed(42)
    device = get_device(a.device)
    rows, feats = [], None
    for task in a.tasks:
        r, feats = probe_task(task, device, Path(a.cache_dir), feats)
        rows += r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
