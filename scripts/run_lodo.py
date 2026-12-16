"""Leave-one-disaster-out (LODO) evaluation: how well do the models work on an unseen disaster?

    python scripts/run_lodo.py [--tasks informative humanitarian damage] [--events hurricane_maria ...]
        [--device auto] [--force]
    # CPU/GPU smoke test (tiny subsets, 1 epoch, writes only under outputs/lodo/smoke):
    python scripts/run_lodo.py --smoke --limit 64 --epochs-override 1 --tasks damage --events srilanka_floods

GPU-heavy (12 runs, ~2.5-3 h on an RTX 5050): confirm before running the full set. Finished runs are
skipped (resume after an interruption) unless --force. Settings: configs/lodo.yaml.
Outputs: reports/lodo.csv, reports/lodo.md, reports/runs/<prefix>_<task>_<event>/.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import pandas as pd
import torch

from disasterlens.models.evaluate import evaluate
from disasterlens.models.train import run as train_run
from disasterlens.utils.config import load_yaml, merge
from disasterlens.utils.runlog import write_json

KEY = ["task", "event"]


def train_config(task: str, event: str, lcfg: dict, a: argparse.Namespace, out_root: Path | None) -> dict:
    """Selected recipe for `task`, pointed at the LODO split of `event`."""
    cfg = merge(load_yaml(a.base_config), load_yaml(lcfg["task_configs"][task]))
    cfg["backbone"] = cfg.get("backbone") or cfg["default_backbone"]
    cfg.update(csv=str(Path(lcfg["lodo_dir"]) / task / f"{event}.csv"), split_col=lcfg["split_col"],
               run_name=f"{lcfg['run_prefix']}_{task}_{event}", num_workers=int(lcfg["num_workers"]),
               device=a.device, pretrained=True)
    if a.limit:
        cfg["limit"] = a.limit
    if a.epochs_override is not None:
        for ph in ("phase1", "phase2"):
            cfg[ph]["epochs"] = min(cfg[ph]["epochs"], a.epochs_override)
    if out_root is not None:  # smoke test: keep everything out of models/ and reports/
        cfg.update(models_dir=str(out_root / "models"), reports_dir=str(out_root / "runs"),
                   run_name=f"smoke_{cfg['run_name']}")
    return cfg


def official_test_csv(task: str, event: str, lcfg: dict, work: Path) -> Path:
    """Rows of `event` in the official test split, as a CSV the evaluator can read (column `split`)."""
    df = pd.read_csv(Path(lcfg["lodo_dir"]) / task / f"{event}.csv", dtype={"image_id": str})
    sub = df[(df["event_name"] == event) & (df["split"] == "test")]
    path = work / f"{task}_{event}_official_test.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    return path


def headline(m: dict, prefix: str) -> dict:
    """n, macro-F1, accuracy and per-class recall with a column prefix."""
    out = {f"{prefix}_n": m["n"], f"{prefix}_macro_f1": round(m["macro_f1"], 4),
           f"{prefix}_acc": round(m["accuracy"], 4)}
    out.update({f"{prefix}_recall_{k}": round(v["recall"], 4) for k, v in m["per_class"].items()})
    return out


def one(task: str, event: str, lcfg: dict, a: argparse.Namespace, out_root: Path | None) -> dict:
    """Train (or reuse) the LODO model for task/event and evaluate the three comparisons."""
    cfg = train_config(task, event, lcfg, a, out_root)
    run_dir = Path(cfg["reports_dir"]) / cfg["run_name"]
    ckpt = Path(cfg["models_dir"]) / task / cfg["run_name"] / "best.pt"
    if ckpt.exists() and (run_dir / "metrics.json").exists() and not a.force:
        print(f"[skip training] {cfg['run_name']} (exists; --force to retrain)")
    else:
        train_run(cfg)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    ev = {"device": a.device, "num_workers": int(lcfg["num_workers"]), "limit": a.limit}
    lodo_all = evaluate(ckpt, "test", cfg["csv"], lcfg["split_col"],
                        out_dir=run_dir / "eval_lodo_all", **ev)
    off_csv = official_test_csv(task, event, lcfg, Path(lcfg["work_dir"]) / ("smoke" if out_root else ""))
    lodo_off = evaluate(ckpt, "test", str(off_csv), "split", out_dir=run_dir / "eval_official_test", **ev)
    seen_ckpt = load_yaml(lcfg["pipeline_config"])[lcfg["pipeline_keys"][task]]
    seen_off = evaluate(seen_ckpt, "test", str(off_csv), "split",
                        out_dir=run_dir / "eval_seen_model_official_test", **ev)
    n_train = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["n_train"]
    row = {"task": task, "event": event, "run_name": cfg["run_name"], "n_train": int(n_train),
           "seen_model": Path(seen_ckpt).parent.name}
    row.update(headline(lodo_all, "lodo_all"))
    row.update(headline(lodo_off, "lodo_official"))
    row.update(headline(seen_off, "seen_official"))
    row["drop_macro_f1"] = round(seen_off["macro_f1"] - lodo_off["macro_f1"], 4)
    write_json(run_dir / "lodo_row.json", row)
    return row


def upsert(path: Path, rows: list[dict]) -> pd.DataFrame:
    """Replace rows with the same task/event, keep the others."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.set_index(KEY).index.isin(new.set_index(KEY).index)]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def markdown(df: pd.DataFrame, min_n: int = 50) -> str:
    """reports/lodo.md: per task/event table plus mean drop per task (small comparisons flagged)."""
    lines = ["# Leave-one-disaster-out (LODO)", "",
             "Generated by `python scripts/run_lodo.py` (settings: `configs/lodo.yaml`). Macro-F1 (accuracy).",
             "", "- **LODO, all event images:** model trained without the event, scored on every image of it.",
             ("- **Seen vs LODO, official test:** the same images (the event's official-test rows), scored "
              "by the pipeline model (trained with the event) and by the LODO model. Drop = seen - LODO."),
             "",
             ("| task | held-out event | train | LODO, all event images | n | seen, official test | "
              "LODO, official test | n | drop |"),
             "|---|---|---:|---|---:|---|---|---:|---:|"]
    for _, r in df.sort_values(KEY).iterrows():
        lines.append(f"| {r.task} | {r.event} | {r.n_train} | {r.lodo_all_macro_f1:.3f} ({r.lodo_all_acc:.3f}) | "
                     f"{r.lodo_all_n} | {r.seen_official_macro_f1:.3f} ({r.seen_official_acc:.3f}) | "
                     f"{r.lodo_official_macro_f1:.3f} ({r.lodo_official_acc:.3f}) | {r.lodo_official_n} | "
                     f"{r.drop_macro_f1:+.3f}{' †' if r.lodo_official_n < min_n else ''} |")
    lines += ["", "## Mean over held-out events", "",
              "| task | events | LODO, all event images | seen, official test | LODO, official test | mean drop |",
              "|---|---:|---:|---:|---:|---:|"]
    for task, g in df.groupby("task"):
        lines.append(f"| {task} | {len(g)} | {g.lodo_all_macro_f1.mean():.3f} | "
                     f"{g.seen_official_macro_f1.mean():.3f} | {g.lodo_official_macro_f1.mean():.3f} | "
                     f"{g.drop_macro_f1.mean():+.3f} |")
    lines += ["", (f"† fewer than {min_n} official-test images: the drop is noisy (a class may be missing); "
              "rely on the all-event-images column there.")]
    lines += ["", ("Per-class recall for every evaluation is in `reports/lodo.csv`; full metrics, "
                   "confusion matrices and predictions in `reports/runs/<run_name>/eval_*`."), ""]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/lodo.yaml")
    ap.add_argument("--base-config", default="configs/train_base.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--events", nargs="*", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true", help="retrain even if the run exists")
    ap.add_argument("--smoke", action="store_true", help="write only under <work_dir>/smoke")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs-override", type=int, default=None)
    a = ap.parse_args()
    lcfg = load_yaml(a.config)
    events = a.events or load_yaml(a.data_config)["lodo"]["holdout_events"]
    tasks = a.tasks or list(lcfg["task_configs"])
    out_root = Path(lcfg["work_dir"]) / "smoke" if a.smoke else None
    csv = (out_root / "lodo.csv") if out_root else Path(lcfg["out_csv"])
    md = (out_root / "lodo.md") if out_root else Path(lcfg["out_md"])
    for task in tasks:
        for event in events:
            print(f"=== LODO {task} / held-out {event}")
            df = upsert(csv, [one(task, event, lcfg, a, out_root)])
            md.write_text(markdown(df, int(lcfg.get("min_compare_n", 50))), encoding="utf-8")
    print(f"-> {csv}, {md}")


if __name__ == "__main__":
    main()
