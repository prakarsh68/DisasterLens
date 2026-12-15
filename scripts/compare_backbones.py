"""Train every backbone of a task, evaluate on dev + test, update reports/backbone_comparison.csv.

    python scripts/compare_backbones.py --config configs/model1_informative.yaml
        [--backbones efficientnet_b0 resnet50] [--limit 200] [--epochs-override 1]
        [--image-root PATH] [--device cuda] [--skip-latency] [--set key=value ...]

GPU-heavy: run on Kaggle (see scripts/kaggle_setup.md). Selection uses dev metrics only;
test numbers are reported, never used to choose.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from disasterlens.models.evaluate import evaluate
from disasterlens.models.factory import count_params_m, load_checkpoint
from disasterlens.models.selection import key_class, select_backbone
from disasterlens.models.train import add_common_args, resolve_config, run


def cpu_latency_ms(checkpoint: str, n: int = 20, warmup: int = 3) -> float:
    """Mean ms per single image (batch 1) on CPU."""
    model, ckpt = load_checkpoint(checkpoint, "cpu")
    x = torch.randn(1, 3, ckpt["img_size"], ckpt["img_size"])
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
    return (time.perf_counter() - t0) / n * 1000


def compare_one(args: argparse.Namespace, backbone: str) -> dict:
    """Train + evaluate one backbone; returns a comparison row."""
    cfg = resolve_config(args, backbone)
    res = run(cfg)
    cls = key_class(cfg.get("selection", {}))
    ev_kw = {"image_root": cfg.get("image_root"), "limit": cfg.get("limit"),
             "device": cfg.get("device", "auto"), "num_workers": int(cfg.get("num_workers", 2))}
    test = evaluate(res["checkpoint"], "test", **ev_kw)
    dev = res["metrics"]["dev"]
    model, _ = load_checkpoint(res["checkpoint"], "cpu")
    row = {"task": cfg["task"], "backbone": backbone,
           "params_m": round(count_params_m(model), 2),
           "dev_macro_f1": round(dev["macro_f1"], 4),
           "test_macro_f1": round(test["macro_f1"], 4), "test_acc": round(test["accuracy"], 4)}
    if cls:
        row[f"recall_{cls}"] = round(test["per_class"][cls]["recall"], 4)
        row[f"dev_recall_{cls}"] = round(dev["per_class"][cls]["recall"], 4)
    row["ms_per_image_cpu"] = None if args.skip_latency else round(cpu_latency_ms(res["checkpoint"]), 1)
    row["run_name"] = res["run_name"]
    row["checkpoint"] = Path(res["checkpoint"]).as_posix()
    return row


def update_csv(path: Path, rows: list[dict]) -> pd.DataFrame:
    """Replace rows with the same (task, backbone) and append the new ones."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["task"], new["backbone"], strict=True))
        old = old[[(t, b) not in keys for t, b in zip(old["task"], old["backbone"], strict=True)]]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(ap)
    ap.add_argument("--backbones", nargs="*", default=None)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--out", default="reports/backbone_comparison.csv")
    args = ap.parse_args()
    cfg = resolve_config(args)
    rows = [compare_one(args, b) for b in (args.backbones or cfg["backbones"])]
    table = update_csv(Path(args.out), rows)
    best = select_backbone(rows, cfg.get("selection", {}))
    print(table[table["task"] == cfg["task"]].to_string(index=False))
    print(f"\nSELECTED {cfg['task']}: {best['backbone']} (run {best['run_name']}) "
          f"-> put {best['checkpoint']} in configs/pipeline.yaml")


if __name__ == "__main__":
    main()
