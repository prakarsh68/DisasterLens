"""M7 tests: end-to-end/safety reports, error analysis, latency and the LODO script helpers.
CPU only, tiny untrained checkpoints, no real data."""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

pytest.importorskip("pytorch_grad_cam")

from disasterlens.evaluation.errors import task_errors, top_mistakes
from disasterlens.evaluation.latency import latency_markdown, time_device
from disasterlens.evaluation.reports import (
    end_to_end_markdown,
    lost_by_class,
    outcome,
    safety_markdown,
    safety_tables,
)
from tests.test_pipeline import L1, _ckpt, _pipeline_cfg

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _preds(rows):
    cols = ["image_id", "label_hum", "label_dmg", "passed", "priority", "needs_review",
            "p_informative", "pred_hum", "pred_dmg"]
    return pd.DataFrame(rows, columns=cols)


HUM = _preds([["a", "affected_people", None, True, 90, False, 0.9, "affected_people", None],
              ["b", "affected_people", None, True, 30, True, 0.55, "rescue_volunteering_donation", None],
              ["c", "affected_people", None, False, 0, False, 0.3, "affected_people", None],
              ["d", "affected_people", None, True, 20, False, 0.95, "not_humanitarian", None],
              ["e", "not_humanitarian", None, True, 10, False, 0.9, "not_humanitarian", None]])
DMG = _preds([["f", "infrastructure_damage", "severe_damage", True, 75, False, 0.9,
               "infrastructure_damage", "severe_damage"],
              ["g", "infrastructure_damage", "severe_damage", True, 40, False, 0.9,
               "infrastructure_damage", "mild_damage"],
              ["h", "infrastructure_damage", "mild_damage", False, 0, False, 0.2,
               "infrastructure_damage", "mild_damage"]])

METRICS = {
    "split": "test", "threshold": 0.49, "severity_routing_rate": 0.95,
    "standalone": {
        "model2a_humanitarian": {"macro_f1": 0.83, "per_class": {"affected_people": {"recall": 0.76}}},
        "model2b_severity": {"macro_f1": 0.67, "per_class": {"severe_damage": {"recall": 0.88}}}},
    "end_to_end": {
        t: {v: {"n": 10, "coverage": 0.9, "conditional": {"macro_f1": 0.8, "accuracy": 0.85},
                "strict": {"macro_f1": 0.7, "accuracy": 0.75,
                           "per_class_recall": {"affected_people": 0.7, "severe_damage": 0.8}}}
            for v in ("all", "clean")}
        for t in ("humanitarian", "severity")}}


def test_lost_by_class_and_end_to_end_md():
    t = lost_by_class(HUM, "label_hum").set_index("class")
    assert t.loc["affected_people", "images"] == 4 and t.loc["affected_people", "lost_by_model1"] == 1
    md = end_to_end_markdown(METRICS, HUM, DMG)
    assert "| humanitarian | all | 10 |" in md and "| **all** | 5 | 1 | 20.0% |" in md


def test_safety_outcomes():
    assert [outcome(r, 50) for _, r in HUM.iloc[:4].iterrows()] == \
        ["surfaced", "needs_review", "filtered_out", "missed_confident"]
    groups = {"affected_people": {"predictions": "humanitarian", "label_col": "label_hum"},
              "severe_damage": {"predictions": "damage", "label_col": "label_dmg"}}
    summary, misses = safety_tables(groups, {"humanitarian": HUM, "damage": DMG}, 50)
    s = summary.set_index("group")
    assert s.loc["affected_people", "n"] == 4 and s.loc["affected_people", "missed_confident"] == 1
    assert s.loc["severe_damage", "surfaced"] == 1 and s.loc["severe_damage", "missed_confident"] == 1
    assert set(misses["image_id"]) == {"b", "c", "d", "g"}
    md = safety_markdown(METRICS, summary, 50)
    assert "| affected_people | 0.760 | 0.700 |" in md and "missed_confident" in md


def _toy_images(tmp_path: Path, n: int = 6) -> pd.DataFrame:
    rows = []
    for i in range(n):
        p = tmp_path / "img" / f"i{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (90, 70), (30 * i, 100, 160)).save(p)
        rows.append({"image_id": f"i{i}", "image_path": str(p), "split": "test"})
    return pd.DataFrame(rows)


def test_top_mistakes_and_task_errors(tmp_path):
    df = _toy_images(tmp_path)
    preds = pd.DataFrame({"image_id": df["image_id"], "true": ["informative"] * 6,
                          "pred": ["informative", "not_informative"] * 3,
                          "confidence": [0.9, 0.6, 0.8, 0.95, 0.7, 0.55]})
    assert top_mistakes(preds, 2)["image_id"].tolist() == ["i3", "i1"]
    pcsv, dcsv = tmp_path / "preds.csv", tmp_path / "data.csv"
    preds.to_csv(pcsv, index=False)
    df.to_csv(dcsv, index=False)
    ckpt = _ckpt(tmp_path / "m1.pt", L1)
    top = task_errors("informative", ckpt, pcsv, dcsv, None, tmp_path / "errors" / "informative",
                      k=2, max_side=64, device=torch.device("cpu"), face_cfg=None)
    out = tmp_path / "errors" / "informative"
    assert top["file"].tolist() == ["01_i3.png", "02_i1.png"]
    assert (out / "01_i3.png").exists() and "| 1 | i3 |" in (out / "index.md").read_text(encoding="utf-8")


def test_latency_on_cpu(tmp_path):
    imgs = [Image.new("RGB", (80, 60), (i * 40, 90, 120)) for i in range(4)]
    r = time_device(_pipeline_cfg(tmp_path, [3.0, -3.0]), "cpu", imgs, warmup=1, gradcam_images=1)
    assert r["device"] == "cpu" and r["n_images"] == 4 and r["ms_per_image"] > 0
    assert r["gradcam_informative"] == 1
    assert "| cpu | cpu |" in latency_markdown([r], 4)


def test_lodo_helpers(tmp_path):
    lodo = _load_script("run_lodo")
    task_dir = tmp_path / "lodo" / "damage"
    task_dir.mkdir(parents=True)
    pd.DataFrame({"image_id": ["1", "2", "3", "4"], "event_name": ["ev", "ev", "ev", "other"],
                  "split": ["test", "train", "test", "test"],
                  "lodo_split": ["test", "test", "test", "train"]}).to_csv(task_dir / "ev.csv", index=False)
    lcfg = {"lodo_dir": str(tmp_path / "lodo"), "split_col": "lodo_split", "run_prefix": "lodo",
            "num_workers": 0, "task_configs": {"damage": "configs/model2b_severity.yaml"}}
    off = pd.read_csv(lodo.official_test_csv("damage", "ev", lcfg, tmp_path / "work"), dtype={"image_id": str})
    assert off["image_id"].tolist() == ["1", "3"]  # event rows in the official test split only

    a = argparse.Namespace(base_config="configs/train_base.yaml", device="cpu", limit=8, epochs_override=1)
    cfg = lodo.train_config("damage", "ev", lcfg, a, tmp_path / "smoke")
    assert cfg["split_col"] == "lodo_split" and cfg["csv"].endswith("ev.csv")
    assert cfg["run_name"] == "smoke_lodo_damage_ev" and cfg["phase2"]["epochs"] == 1
    assert cfg["soft_targets"]["enabled"] and cfg["models_dir"].startswith(str(tmp_path))

    row = {"task": "damage", "event": "ev", "n_train": 10, "lodo_all_macro_f1": 0.5, "lodo_all_acc": 0.6,
           "lodo_all_n": 3, "seen_official_macro_f1": 0.7, "seen_official_acc": 0.8,
           "lodo_official_macro_f1": 0.55, "lodo_official_acc": 0.65, "lodo_official_n": 2,
           "drop_macro_f1": 0.15}
    path = tmp_path / "lodo.csv"
    lodo.upsert(path, [row])
    df = lodo.upsert(path, [{**row, "drop_macro_f1": 0.2}])  # same key: replaced, not duplicated
    assert len(df) == 1 and df["drop_macro_f1"].iloc[0] == 0.2
    assert "| damage | ev | 10 |" in lodo.markdown(df) and "+0.200" in lodo.markdown(df)
