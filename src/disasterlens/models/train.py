"""Generic trainer for all three DisasterLens models (driven entirely by config).

    python -m disasterlens.models.train --config configs/model1_informative.yaml
        [--backbone resnet50] [--limit 200] [--epochs-override 1] [--image-root PATH]
        [--device auto|cpu|cuda] [--no-pretrained] [--set phase2.lr_backbone=5e-5]

Phase 1 trains the head with the backbone frozen; phase 2 fine-tunes everything with two
learning rates, cosine schedule + warmup. The best epoch by dev macro-F1 is kept.
Outputs: <models_dir>/<task>/<run>/best.pt + label_map.json and <reports_dir>/<run>/
(config.yaml, metrics.json, history.csv, confusion_matrix.png, classification_report.txt,
git_commit.txt).
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from disasterlens.data.dataset import CrisisImageDataset, class_weights, make_loader
from disasterlens.data.transforms import build_transforms
from disasterlens.models import factory
from disasterlens.models.metrics import (
    classification_report_text,
    compute_metrics,
    plot_confusion_matrix,
)
from disasterlens.utils.config import apply_overrides, load_yaml, merge
from disasterlens.utils.device import get_device
from disasterlens.utils.paths import run_name as make_run_name
from disasterlens.utils.runlog import git_commit, write_history, write_json, write_yaml
from disasterlens.utils.seed import set_seed

# ----------------------------------------------------------------------------- config


def add_common_args(ap: argparse.ArgumentParser) -> None:
    """CLI flags shared by train.py and scripts that wrap it."""
    ap.add_argument("--config", required=True, help="task config, e.g. configs/model1_informative.yaml")
    ap.add_argument("--base-config", default="configs/train_base.yaml")
    ap.add_argument("--limit", type=int, default=None, help="max rows per split (smoke tests)")
    ap.add_argument("--epochs-override", type=int, default=None,
                    help="cap phase1 and phase2 epochs at N each (smoke tests)")
    ap.add_argument("--image-root", default=None)
    ap.add_argument("--device", default=None, choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")


def resolve_config(args: argparse.Namespace, backbone: str | None = None) -> dict:
    """Merge base + task config, apply CLI flags and `--set` overrides."""
    cfg = merge(load_yaml(args.base_config), load_yaml(args.config))
    cfg = apply_overrides(cfg, args.overrides)
    cfg["backbone"] = backbone or getattr(args, "backbone", None) or cfg.get("backbone") \
        or cfg["default_backbone"]
    if args.image_root:
        cfg["image_root"] = args.image_root
    if args.device:
        cfg["device"] = args.device
    if args.limit:
        cfg["limit"] = args.limit
    if args.no_pretrained:
        cfg["pretrained"] = False
    if args.epochs_override is not None:
        n = args.epochs_override
        cfg["phase1"]["epochs"] = min(cfg["phase1"]["epochs"], n)
        cfg["phase2"]["epochs"] = min(cfg["phase2"]["epochs"], n)
    cfg.setdefault("pretrained", True)
    return cfg


# ----------------------------------------------------------------------------- data


def build_datasets(cfg: dict, data_cfg: dict) -> tuple[CrisisImageDataset, CrisisImageDataset]:
    """Train (augmented) and dev (eval transform) datasets from the task CSV.

    `augment.hflip` / `augment.policy`, `min_label_conf` and `soft_targets` (ordinal soft labels
    from annotator agreement) apply to the training split only.
    """
    common = {"image_root": cfg.get("image_root"), "limit": cfg.get("limit"),
              "split_col": cfg.get("split_col", "split"),
              "num_classes": len(load_yaml(cfg["label_map"])["labels"])}
    aug = cfg.get("augment") or {}
    tr_tf = build_transforms(data_cfg["img_size"], True, data_cfg["mean"], data_cfg["std"],
                             hflip=bool(aug.get("hflip", True)), policy=aug.get("policy"))
    ev_tf = build_transforms(data_cfg["img_size"], False, data_cfg["mean"], data_cfg["std"])
    soft = cfg.get("soft_targets")
    if soft and soft.get("enabled", True):
        labels = load_yaml(cfg["label_map"])["labels"]
        if list(soft.get("order", [])) != list(labels):
            raise ValueError(f"soft_targets.order {soft.get('order')} must equal the label map "
                             f"order {labels} (ordinal targets use label_id adjacency)")
    train = CrisisImageDataset(cfg["csv"], cfg.get("train_split", "train"), tr_tf, **common,
                               min_label_conf=cfg.get("min_label_conf"), soft_targets=soft)
    dev = CrisisImageDataset(cfg["csv"], cfg.get("dev_split", "dev"), ev_tf, **common)
    return train, dev


def make_criterion(cfg: dict, counts: list[int], device: torch.device) -> nn.Module:
    """Cross-entropy with optional inverse-frequency class weights and label smoothing."""
    weight = None
    if cfg.get("class_weighting", "none") == "inverse_freq":
        w = class_weights(counts, cap=float(cfg.get("class_weight_cap", 10.0)),
                          power=float(cfg.get("class_weight_power", 1.0)))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=float(cfg.get("label_smoothing", 0)))


# ----------------------------------------------------------------------------- optimisation


def cosine_with_warmup(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int,
                       kind: str = "cosine") -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup then cosine decay to 0 (or constant if kind == 'none')."""

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        if kind != "cosine":
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def phase_optimizer(model: nn.Module, cfg: dict, phase: int, steps_per_epoch: int):
    """AdamW + scheduler for phase 1 (head only) or phase 2 (all params, two lr groups)."""
    p1, p2 = cfg["phase1"], cfg["phase2"]
    if phase == 1:
        factory.freeze_backbone(model)
        opt = torch.optim.AdamW(factory.head_parameters(model), lr=float(p1["lr"]),
                                weight_decay=float(p1.get("weight_decay", 0.0)))
        total, warm = p1["epochs"] * steps_per_epoch, 0
    else:
        factory.unfreeze_all(model)
        ld = p2.get("layer_decay")
        groups = factory.param_groups(model, float(p2["lr_backbone"]), float(p2["lr_head"]),
                                      float(p2.get("weight_decay", 0.0)),
                                      float(ld) if ld else None)
        opt = torch.optim.AdamW(groups)
        total = p2["epochs"] * steps_per_epoch
        warm = int(p2.get("warmup_epochs", 0)) * steps_per_epoch
    return opt, cosine_with_warmup(opt, total, warm, cfg.get("scheduler", "cosine"))


# ----------------------------------------------------------------------------- loops


def _autocast(device: torch.device, amp: bool):
    """Mixed precision context on CUDA only."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda")


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, amp: bool,
                    grad_clip: float | None, desc: str = "train", ema=None) -> float:
    """One pass over `loader`; returns mean training loss. Updates `ema` after each step."""
    model.train()
    total, n = 0.0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.inference_mode()
def predict(model, loader, device, amp: bool = False, criterion: nn.Module | None = None,
            desc: str = "eval", tta: bool = False) -> dict:
    """Run the model over `loader`; returns y_true, y_pred, probs (numpy) and mean loss.

    With `tta`, probabilities are averaged over the image and its horizontal flip.
    """
    model.eval()
    ys, probs, total = [], [], 0.0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(x)
        if criterion is not None:
            total += criterion(logits.float(), y).item() * len(y)
        prob = torch.softmax(logits.float(), dim=1)
        if tta:
            with _autocast(device, amp):
                flipped = model(torch.flip(x, dims=[3]))
            prob = (prob + torch.softmax(flipped.float(), dim=1)) / 2
        probs.append(prob.cpu())
        ys.append(y.cpu())
    p = torch.cat(probs).numpy()
    y_true = torch.cat(ys).numpy()
    return {"y_true": y_true, "y_pred": p.argmax(1), "probs": p,
            "loss": total / max(len(y_true), 1)}


# ----------------------------------------------------------------------------- run


def warm_start(model: nn.Module, cfg: dict, labels: list[str]) -> None:
    """Load weights from `cfg['init_checkpoint']` (e.g. a model pretrained on extra data).

    The checkpoint must use the same backbone and label order; otherwise ValueError.
    """
    path = cfg.get("init_checkpoint")
    if not path:
        return
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["backbone"] != cfg["backbone"] or ckpt["label_map"]["labels"] != labels:
        raise ValueError(f"init_checkpoint {path} has backbone {ckpt['backbone']} / labels "
                         f"{ckpt['label_map']['labels']}; expected {cfg['backbone']} / {labels}")
    model.load_state_dict(ckpt["state_dict"])
    print(f"warm start from {path}")


def make_ema(model: nn.Module, cfg: dict):
    """timm ModelEmaV3 for phase 2 when `ema.enabled`; evaluation and checkpoints then use it."""
    ecfg = cfg.get("ema") or {}
    if not ecfg.get("enabled"):
        return None
    from timm.utils import ModelEmaV3

    return ModelEmaV3(model, decay=float(ecfg.get("decay", 0.999)))


def _epoch_plan(cfg: dict) -> list[int]:
    """List of phase ids, one entry per epoch (phase 1 epochs, then phase 2 epochs)."""
    return [1] * int(cfg["phase1"]["epochs"]) + [2] * int(cfg["phase2"]["epochs"])


def fit(model, cfg: dict, train_dl, dev_dl, criterion, device, labels: list[str]) -> dict:
    """Two-phase training with dev evaluation, best-state tracking and early stopping."""
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    patience = int(cfg.get("early_stopping", {}).get("patience", 0)) or None
    best = {"dev_macro_f1": -1.0, "epoch": 0, "state": None, "eval": None}
    history, bad_epochs, current_phase, opt, sched, ema = [], 0, 0, None, None, None
    for epoch, phase in enumerate(_epoch_plan(cfg), start=1):
        if phase != current_phase:
            opt = sched = None
            if device.type == "cuda":
                torch.cuda.empty_cache()  # release phase-1 / eval blocks before the big phase
            opt, sched = phase_optimizer(model, cfg, phase, len(train_dl))
            current_phase, bad_epochs = phase, 0
            if phase == 2:
                ema = make_ema(model, cfg)
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_dl, criterion, opt, sched, scaler, device, amp,
                                  cfg.get("grad_clip"), desc=f"ep{epoch} p{phase}", ema=ema)
        eval_model = ema.module if ema is not None else model
        ev = predict(eval_model, dev_dl, device, amp, criterion, desc=f"dev ep{epoch}")
        m = compute_metrics(ev["y_true"], ev["y_pred"], labels)
        history.append({"epoch": epoch, "phase": phase, "train_loss": round(tr_loss, 5),
                        "dev_loss": round(ev["loss"], 5), "dev_macro_f1": round(m["macro_f1"], 5),
                        "dev_accuracy": round(m["accuracy"], 5),
                        "lr": opt.param_groups[-1]["lr"], "time_s": round(time.time() - t0, 1)})
        print(f"epoch {epoch} phase {phase}: train_loss={tr_loss:.4f} dev_loss={ev['loss']:.4f} "
              f"dev_macro_f1={m['macro_f1']:.4f}")
        if m["macro_f1"] > best["dev_macro_f1"]:
            state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            best = {"dev_macro_f1": m["macro_f1"], "epoch": epoch, "state": state,
                    "eval": ev, "metrics": m}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if phase == 2 and patience and bad_epochs >= patience:
                print(f"early stopping after epoch {epoch} (patience {patience})")
                break
    best["history"] = history
    return best


def write_run_outputs(run_dir: Path, cfg: dict, best: dict, labels: list[str], extra: dict) -> dict:
    """Write config, metrics, history, confusion matrix, report and git hash for a run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ev, m = best["eval"], best["metrics"]
    metrics = {"best_epoch": best["epoch"], "dev_macro_f1": m["macro_f1"], "dev": m, **extra}
    write_yaml(run_dir / "config.yaml", cfg)
    write_json(run_dir / "metrics.json", metrics)
    write_history(run_dir / "history.csv", best["history"])
    plot_confusion_matrix(m["confusion_matrix"], labels, run_dir / "confusion_matrix.png",
                          title=f"{cfg['task']} / {cfg['backbone']} (dev)")
    (run_dir / "classification_report.txt").write_text(
        classification_report_text(ev["y_true"], ev["y_pred"], labels), encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
    return metrics


def run(cfg: dict) -> dict:
    """Train one model from a resolved config; returns run info (name, paths, metrics)."""
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(cfg.get("device", "auto"))
    label_map = load_yaml(cfg["label_map"])
    labels = label_map["labels"]
    model = factory.create_model(cfg["backbone"], len(labels), bool(cfg.get("pretrained", True)),
                                 img_size=cfg.get("img_size"))
    warm_start(model, cfg, labels)
    if cfg.get("grad_checkpointing"):
        model.set_grad_checkpointing(True)  # recompute activations in backward: far less memory
    data_cfg = factory.get_data_config(model, cfg.get("img_size"))
    train_ds, dev_ds = build_datasets(cfg, data_cfg)
    counts = train_ds.class_counts()
    workers = int(cfg.get("num_workers", 2))
    train_dl = make_loader(train_ds, int(cfg["batch_size"]), True, workers,
                           bool(cfg.get("weighted_sampler")), int(cfg.get("seed", 42)))
    dev_dl = make_loader(dev_ds, int(cfg.get("eval_batch_size", cfg["batch_size"])), False, workers)
    criterion = make_criterion(cfg, counts, device)
    name = cfg.get("run_name") or make_run_name(cfg["task"], cfg["backbone"])
    cfg = {**copy.deepcopy(cfg), "run_name": name}
    print(f"run {name}: device={device} train={len(train_ds)} dev={len(dev_ds)} counts={counts}")

    best = fit(model.to(device), cfg, train_dl, dev_dl, criterion, device, labels)
    extra = {"train_class_counts": counts, "n_train": len(train_ds), "n_dev": len(dev_ds),
             "params_m": round(factory.count_params_m(model), 3), "device": str(device)}
    metrics = write_run_outputs(Path(cfg["reports_dir"]) / name, cfg, best, labels, extra)
    model_dir = Path(cfg["models_dir"]) / cfg["task"] / name
    ckpt = factory.save_checkpoint(
        model_dir / "best.pt", model, cfg["backbone"], label_map, data_cfg, cfg,
        {"dev_macro_f1": metrics["dev_macro_f1"], "best_epoch": best["epoch"]}, best["state"])
    write_json(model_dir / "label_map.json", label_map)
    print(f"DONE {name}: best dev macro-F1={metrics['dev_macro_f1']:.4f} at epoch {best['epoch']} "
          f"-> {ckpt}")
    return {"run_name": name, "checkpoint": str(ckpt), "run_dir": str(Path(cfg["reports_dir"]) / name),
            "metrics": metrics, "config": cfg, "dev_probs": np.asarray(best["eval"]["probs"])}


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Train one DisasterLens model.")
    add_common_args(ap)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    cfg = resolve_config(args)
    if args.run_name:
        cfg["run_name"] = args.run_name
    run(cfg)


if __name__ == "__main__":
    main()
