"""End-to-end evaluation of the three-stage pipeline on the official test split.

    python -m disasterlens.pipeline.evaluate_pipeline [--config configs/pipeline.yaml] [--split test]

Reports (to <eval_out_dir>/: metrics.json, summary.md, predictions.csv, confusion_*.png):
  * each model on its own test set (Model 1 at the tuned threshold);
  * stage-2 metrics on Model 1's predicted-informative set (docs/PROJECT_SPEC.md §6):
      coverage, conditional metrics (images that pass Model 1) and strict metrics (images Model 1
      filtered out count as errors);
    in two views, because CrisisMMD's official splits were drawn per task: "all" = every stage-2 test
    image (Model 1 trained on many of them, so gating is optimistic) and "clean" = images that are
    also in Model 1's test split;
  * priority ranking quality against a reference priority computed from the ground-truth labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score

from disasterlens.models.metrics import compute_metrics, plot_confusion_matrix
from disasterlens.pipeline.batch import checkpoint_config, predict_probs
from disasterlens.pipeline.priority import needs_review, priority_score
from disasterlens.utils.config import load_yaml
from disasterlens.utils.device import get_device
from disasterlens.utils.runlog import git_commit, write_json

FILTERED = "filtered_out"


def headline(m: dict) -> dict:
    """Compact metric summary: macro-F1, accuracy, n and per-class precision/recall/F1."""
    return {"macro_f1": round(m["macro_f1"], 4), "accuracy": round(m["accuracy"], 4), "n": m["n"],
            "per_class": {c: {k: round(v[k], 4) for k in ("precision", "recall", "f1", "support")}
                          for c, v in m["per_class"].items()}}


def label_ids(values: pd.Series, labels: list[str]) -> list[int]:
    """Integer ids of string labels; unknown labels raise."""
    idx = {lab: i for i, lab in enumerate(labels)}
    return [idx[v] for v in values]


def argmax_labels(probs: pd.DataFrame, labels: list[str]) -> pd.Series:
    """Predicted label per row from prob_<label> columns."""
    cols = [f"prob_{lab}" for lab in labels]
    return pd.Series(np.asarray(labels)[probs[cols].to_numpy().argmax(1)], index=probs.index)


def stage2_metrics(true: pd.Series, pred: pd.Series, passed: pd.Series, labels: list[str]) -> dict:
    """Coverage, conditional metrics on passed rows, strict metrics with filtered rows as errors."""
    out = {"n": len(true), "coverage": round(float(passed.mean()), 4) if len(true) else None}
    if len(true) == 0:
        return {**out, "strict": {"macro_f1": None, "accuracy": None, "per_class_recall": {}}}
    if passed.sum() > 0:
        out["conditional"] = headline(compute_metrics(label_ids(true[passed], labels),
                                                      label_ids(pred[passed], labels), labels))
    strict_pred = pred.where(passed, FILTERED)
    out["strict"] = {
        "macro_f1": round(float(f1_score(true, strict_pred, labels=labels, average="macro",
                                         zero_division=0)), 4),
        "accuracy": round(float((strict_pred == true).mean()), 4),
        "per_class_recall": {lab: round(float(((strict_pred == lab) & (true == lab)).sum()
                                              / max((true == lab).sum(), 1)), 4) for lab in labels},
    }
    return out


def reference_priority(category: str, severity: str | None, pcfg: dict) -> int:
    """Priority from ground-truth labels (one-hot category, one-hot severity if known, p_inf = 1)."""
    cats = {c: float(c == category) for c in pcfg["category_weight"]}
    sev = None if severity is None or pd.isna(severity) else \
        {s: float(s == severity) for s in pcfg["severity_value"]}
    return priority_score(cats, sev, 1.0, pcfg)


def _probs_dict(row: pd.Series, labels: list[str]) -> dict[str, float]:
    return {lab: float(row[f"prob_{lab}"]) for lab in labels}


def score_rows(df: pd.DataFrame, cat_labels: list[str], sev_labels: list[str], pcfg: dict,
               threshold: float) -> pd.DataFrame:
    """Add priority, needs_review and reference priority columns to stage-2 rows."""
    pr, rv, ref = [], [], []
    for _, r in df.iterrows():
        p_inf = float(r["p_informative"])
        cats, sevs = _probs_dict(r, cat_labels), _probs_dict(r, sev_labels)
        top = max(cats, key=cats.get)
        if p_inf >= threshold:
            pr.append(priority_score(cats, sevs, p_inf, pcfg))
            rv.append(needs_review(p_inf, top, cats[top], max(sevs.values()), pcfg))
        else:
            pr.append(0)
            rv.append(False)
        ref.append(reference_priority(r["label_hum"], r.get("label_dmg"), pcfg))
    return df.assign(priority=pr, needs_review=rv, priority_ref=ref)


def priority_metrics(scored: pd.DataFrame) -> dict:
    """Rank agreement with the reference priority and mean priority per ground-truth group."""
    rho = spearmanr(scored["priority"], scored["priority_ref"]).statistic
    by_cat = scored.groupby("label_hum")["priority"].agg(["mean", "count"]).round(1)
    infra = scored[scored["label_dmg"].notna()]
    by_sev = infra.groupby("label_dmg")["priority"].agg(["mean", "count"]).round(1)
    return {"spearman_vs_reference": round(float(rho), 4), "n": len(scored),
            "mean_priority_by_category": by_cat.to_dict(orient="index"),
            "mean_priority_by_severity_infrastructure": by_sev.to_dict(orient="index")}


def review_metrics(scored: pd.DataFrame) -> dict:
    """How often review is flagged and how accurate Model 2A is with and without the flag."""
    passed = scored[scored["p_informative"] >= scored.attrs["threshold"]]
    ok = passed["pred_hum"] == passed["label_hum"]
    flag = passed["needs_review"]
    return {"rate": round(float(flag.mean()), 4), "n": len(passed),
            "acc_2a_flagged": round(float(ok[flag].mean()), 4) if flag.any() else None,
            "acc_2a_not_flagged": round(float(ok[~flag].mean()), 4) if (~flag).any() else None}


def _md_table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n" for r in rows)


def summary_markdown(m: dict) -> str:
    """Human-readable report built only from the metrics dict."""
    s = ["# Pipeline evaluation (generated by disasterlens.pipeline.evaluate_pipeline)", "",
         f"Split: `{m['split']}` · threshold {m['threshold']} · git `{m['git_commit']}`", "",
         "## Each model on its own test set", ""]
    rows = [{"model": k, "macro-F1": v["macro_f1"], "accuracy": v["accuracy"], "n": v["n"]}
            for k, v in m["standalone"].items()]
    s += [_md_table(rows, ["model", "macro-F1", "accuracy", "n"])]
    for k, v in m["standalone"].items():
        s += [f"**{k}** per class:", ""]
        s += [_md_table([{"class": c, **pc} for c, pc in v["per_class"].items()],
                        ["class", "precision", "recall", "f1", "support"])]
    s += [f"Model 2B quadratic weighted kappa: {m['severity_qwk']}", "",
          "## End to end (stage 2 on Model 1's predicted-informative set)", "",
          ("*all* = every stage-2 test image (Model 1 was trained on many of them: optimistic); "
           "*clean* = images also in Model 1's test split. *strict* counts images Model 1 "
           "filtered out as errors."), ""]
    rows = []
    for task, views in m["end_to_end"].items():
        for view, v in views.items():
            c = v.get("conditional", {})
            rows.append({"task": task, "view": view, "n": v["n"], "coverage": v["coverage"],
                         "cond. macro-F1": c.get("macro_f1"), "cond. acc": c.get("accuracy"),
                         "strict macro-F1": v["strict"]["macro_f1"],
                         "strict acc": v["strict"]["accuracy"]})
    s += [_md_table(rows, ["task", "view", "n", "coverage", "cond. macro-F1", "cond. acc",
                           "strict macro-F1", "strict acc"])]
    s += [("Damage-test images that pass Model 1 and that Model 2A routes to a severity "
           f"category: {m['severity_routing_rate']}"), ""]
    p = m["priority"]
    s += ["## Priority", "",
          (f"Spearman vs ground-truth reference priority: **{p['spearman_vs_reference']}** "
           f"(n={p['n']})"), "", "Mean priority by true category:", ""]
    s += [_md_table([{"category": k, **v} for k, v in p["mean_priority_by_category"].items()],
                    ["category", "mean", "count"])]
    s += ["Mean priority by true severity (infrastructure images with damage labels):", ""]
    s += [_md_table([{"severity": k, **v}
                     for k, v in p["mean_priority_by_severity_infrastructure"].items()],
                    ["severity", "mean", "count"])]
    r = m["needs_review"]
    s += [(f"needs_review: {r['rate']:.1%} of {r['n']} passed images; Model 2A accuracy "
           f"{r['acc_2a_flagged']} when flagged vs {r['acc_2a_not_flagged']} when not."), ""]
    return "\n".join(s)


def run(config: str | Path = "configs/pipeline.yaml", split: str = "test", device: str = "auto",
        num_workers: int = 2, out_dir: str | Path | None = None, limit: int | None = None) -> dict:
    """Run the evaluation; returns the metrics dict (also written to disk)."""
    cfg = load_yaml(config)
    pcfg = load_yaml(cfg["priority_config"])
    dev = get_device(device)
    thr = float(cfg.get("informative_threshold", 0.5))
    inf_label = cfg.get("informative_label", "informative")
    c1, c2a, c2b = (checkpoint_config(cfg[k]) for k in ("model1", "model2a", "model2b"))

    def split_rows(c: dict) -> pd.DataFrame:
        df = pd.read_csv(c["csv"], dtype={"image_id": str})
        df = df[df[c.get("split_col", "split")] == split]
        return df.head(limit) if limit else df

    inf, hum, dmg = split_rows(c1), split_rows(c2a), split_rows(c2b)
    stage2 = pd.concat([hum, dmg])[["image_id", "image_path"]].drop_duplicates("image_id")
    every = pd.concat([inf[["image_id", "image_path"]], stage2]).drop_duplicates("image_id")
    root = c1.get("image_root")
    p1 = predict_probs(cfg["model1"], every, dev, root, num_workers=num_workers)
    p2a = predict_probs(cfg["model2a"], stage2, dev, root, num_workers=num_workers)
    p2b = predict_probs(cfg["model2b"], stage2, dev, root, num_workers=num_workers)
    p_inf = p1.set_index("image_id")[f"prob_{inf_label}"]
    l1, l2a, l2b = c1["labels"], c2a["labels"], c2b["labels"]
    not_inf = next(lab for lab in l1 if lab != inf_label)

    # standalone
    inf = inf.assign(pred=np.where(inf["image_id"].map(p_inf) >= thr, inf_label, not_inf))
    hum = hum.merge(p2a, on="image_id").merge(p2b, on="image_id")
    dmg = dmg.merge(p2b, on="image_id").merge(p2a, on="image_id")
    for df in (hum, dmg):
        df["p_informative"] = df["image_id"].map(p_inf)
        df["passed"] = df["p_informative"] >= thr
        df["pred_hum"] = argmax_labels(df, l2a)
        df["pred_dmg"] = argmax_labels(df, l2b)
    std = {"model1_informative": compute_metrics(label_ids(inf["label"], l1),
                                                 label_ids(inf["pred"], l1), l1),
           "model2a_humanitarian": compute_metrics(label_ids(hum["label"], l2a),
                                                   label_ids(hum["pred_hum"], l2a), l2a),
           "model2b_severity": compute_metrics(label_ids(dmg["label"], l2b),
                                               label_ids(dmg["pred_dmg"], l2b), l2b)}
    qwk = cohen_kappa_score(label_ids(dmg["label"], l2b), label_ids(dmg["pred_dmg"], l2b),
                            weights="quadratic")

    # end to end
    inf_test_ids = set(inf["image_id"])
    e2e = {}
    for task, df, true_col, pred_col, labels in (("humanitarian", hum, "label", "pred_hum", l2a),
                                                 ("severity", dmg, "label", "pred_dmg", l2b)):
        clean = df["image_id"].isin(inf_test_ids)
        e2e[task] = {view: stage2_metrics(d[true_col], d[pred_col], d["passed"], labels)
                     for view, d in (("all", df), ("clean", df[clean]))}
    routed = dmg[dmg["passed"]]["pred_hum"].isin(pcfg.get("severity_categories", []))

    # priority and review on humanitarian test images
    # Ground-truth severity is a label of the image, valid whichever split the damage task put it in.
    dmg_all = pd.read_csv(c2b["csv"], dtype={"image_id": str})
    sev_of = dmg_all.set_index("image_id")["label"]
    hum = hum.rename(columns={"label": "label_hum"}).assign(
        label_dmg=lambda d: d["image_id"].map(sev_of))
    scored = score_rows(hum, l2a, l2b, pcfg, thr)
    scored.attrs["threshold"] = thr
    m = {"split": split, "threshold": thr, "git_commit": git_commit(),
         "checkpoints": {k: cfg[k] for k in ("model1", "model2a", "model2b")},
         "standalone": {k: headline(v) for k, v in std.items()},
         "severity_qwk": round(float(qwk), 4), "end_to_end": e2e,
         # share of passed damage-test images that Model 2A routes to a severity category
         "severity_routing_rate": round(float(routed.mean()), 4) if len(routed) else None,
         "priority": priority_metrics(scored[scored["passed"]]),
         "needs_review": review_metrics(scored)}

    out = Path(out_dir or cfg.get("eval_out_dir", "reports/pipeline_eval"))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", m)
    (out / "summary.md").write_text(summary_markdown(m), encoding="utf-8")
    for key, labels in (("model2a_humanitarian", l2a), ("model2b_severity", l2b),
                        ("model1_informative", l1)):
        plot_confusion_matrix(std[key]["confusion_matrix"], labels,
                              out / f"confusion_{key}_{split}.png", title=f"{key} ({split})")
    keep = ["image_id", "label_hum", "label_dmg", "p_informative", "passed", "pred_hum",
            "pred_dmg", "priority", "priority_ref", "needs_review"]
    probs = [c for c in scored.columns if c.startswith("prob_")]
    scored[keep + probs].round(4).to_csv(out / f"predictions_{split}.csv", index=False)
    # Same table for the damage split's images (ground-truth category looked up like severity above).
    hum_of = pd.read_csv(c2a["csv"], dtype={"image_id": str}).set_index("image_id")["label"]
    dscored = score_rows(dmg.rename(columns={"label": "label_dmg"}).assign(
        label_hum=lambda d: d["image_id"].map(hum_of)), l2a, l2b, pcfg, thr)
    dscored[keep + probs].round(4).to_csv(out / f"predictions_damage_{split}.csv", index=False)
    print((out / "summary.md").read_text(encoding="utf-8"))
    return m


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="End-to-end pipeline evaluation.")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit", type=int, default=None, help="rows per task (smoke tests)")
    a = ap.parse_args()
    run(a.config, a.split, a.device, a.num_workers, a.out_dir, a.limit)


if __name__ == "__main__":
    main()
