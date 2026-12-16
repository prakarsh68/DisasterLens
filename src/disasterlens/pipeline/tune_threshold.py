"""Tune Model 1's p(informative) threshold on dev and store it in configs/pipeline.yaml.

    python -m disasterlens.pipeline.tune_threshold [--config configs/pipeline.yaml] [--dry-run]

Rule (docs/PROJECT_SPEC.md §6): among thresholds with recall(informative) >= min_recall, take the one
with the best dev macro-F1 (ties: closest to 0.5). Writes reports/pipeline_eval/threshold_dev.csv.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from disasterlens.pipeline.batch import checkpoint_config, predict_probs
from disasterlens.utils.config import load_yaml
from disasterlens.utils.device import get_device


def threshold_table(p_inf: np.ndarray, is_inf: np.ndarray, step: float = 0.01) -> pd.DataFrame:
    """Recall(informative), macro-F1 and accuracy for each threshold in (0, 1) on a `step` grid."""
    rows = []
    for t in np.round(np.arange(step, 1.0, step), 6):
        pred = p_inf >= t
        rows.append({"threshold": float(t),
                     "recall_informative": recall_score(is_inf, pred, zero_division=0),
                     "recall_not_informative": recall_score(~is_inf, ~pred, zero_division=0),
                     "macro_f1": f1_score(is_inf, pred, average="macro", zero_division=0),
                     "accuracy": float((pred == is_inf).mean())})
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, min_recall: float) -> float:
    """Best macro-F1 among thresholds meeting the recall floor; ties go to the one closest to 0.5."""
    ok = table[table["recall_informative"] >= min_recall]
    if ok.empty:
        raise ValueError(f"no threshold reaches recall(informative) >= {min_recall}")
    best = ok[np.isclose(ok["macro_f1"], ok["macro_f1"].max(), atol=1e-12)]
    return float(best.loc[(best["threshold"] - 0.5).abs().idxmin(), "threshold"])


def set_threshold_line(yaml_text: str, value: float, comment: str) -> str:
    """Replace the `informative_threshold:` line (keeping the rest of the file and its comments)."""
    new_line = f"informative_threshold: {value:.2f}   # {comment}"
    out, n = re.subn(r"(?m)^informative_threshold:.*$", new_line, yaml_text)
    if n != 1:
        raise ValueError("expected exactly one `informative_threshold:` line")
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Tune the Model 1 threshold on dev.")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="do not modify the pipeline config")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    tune = cfg.get("threshold_tuning", {})
    min_recall, step = float(tune.get("min_recall", 0.9)), float(tune.get("step", 0.01))
    mcfg = checkpoint_config(cfg["model1"])
    df = pd.read_csv(mcfg["csv"], dtype={"image_id": str})
    dev = df[df[mcfg.get("split_col", "split")] == mcfg.get("dev_split", "dev")]
    probs = predict_probs(cfg["model1"], dev, get_device(a.device), mcfg.get("image_root"),
                          num_workers=a.num_workers)
    inf_label = cfg.get("informative_label", "informative")
    is_inf = (dev["label"] == inf_label).to_numpy()
    table = threshold_table(probs[f"prob_{inf_label}"].to_numpy(), is_inf, step)
    t = choose_threshold(table, min_recall)
    out_dir = Path(cfg.get("eval_out_dir", "reports/pipeline_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "threshold_dev.csv", index=False)
    row = table.loc[np.isclose(table["threshold"], t)].iloc[0]
    msg = (f"tuned on dev: recall(informative) {row.recall_informative:.3f}, "
           f"macro-F1 {row.macro_f1:.4f}, acc {row.accuracy:.4f} (min_recall {min_recall})")
    print(f"threshold {t:.2f}: {msg}")
    if not a.dry_run:
        p = Path(a.config)
        p.write_text(set_threshold_line(p.read_text(encoding="utf-8"), t, msg), encoding="utf-8")
        print(f"wrote informative_threshold to {p}")


if __name__ == "__main__":
    main()
