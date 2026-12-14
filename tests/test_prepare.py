"""Tests for the M1 data scripts using a tiny fake CrisisMMD-shaped dataset."""

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from disasterlens.data.inspect_data import profile
from disasterlens.data.io import load_records, normalize_label
from disasterlens.data.prepare import prepare_task

HUM = ["affected_individuals", "infrastructure_and_utility_damage", "not_humanitarian",
       "rescue_volunteering_or_donation_effort", "vehicle_damage", "other_relevant_information"]
DMG = ["little_or_no_damage", "mild_damage", "severe_damage"]


def _make_dataset(root: Path, jsonl: bool = False) -> dict:
    """Create 3 splits x 6 images per task, with matching image files."""
    for split_i, split in enumerate(["train", "dev", "test"]):
        recs = {"informative": [], "humanitarian": [], "damage": []}
        for i in range(6):
            iid = f"{split_i}{i:03d}_0"
            rel = f"data_image/fake_event/1_1_2017/{iid}.jpg"
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 24), (i * 30, 10, 10)).save(p)
            base = {"event_name": "fake_event", "tweet_id": iid[:4], "image_id": iid,
                    "tweet_text": "t", "image_path": rel, "image": rel}
            recs["informative"].append({**base, "label": "informative" if i % 3 else "not_informative"})
            recs["humanitarian"].append({**base, "label": HUM[i % len(HUM)]})
            recs["damage"].append({**base, "label": DMG[i % 3]})
        for task, rows in recs.items():
            d = root / task
            d.mkdir(parents=True, exist_ok=True)
            if jsonl:
                (d / f"{split}.json").write_text("\n".join(json.dumps(r) for r in rows))
            else:
                (d / f"{split}.json").write_text(json.dumps(rows))
    return yaml.safe_load(Path("configs/data.yaml").read_text())


@pytest.mark.parametrize("jsonl", [False, True])
def test_load_records_formats(tmp_path, jsonl):
    _make_dataset(tmp_path, jsonl=jsonl)
    df = load_records(tmp_path / "informative" / "train.json")
    assert len(df) == 6 and "label" in df.columns


def test_normalize_label():
    assert normalize_label(" Mild Damage ") == "mild_damage"
    assert normalize_label("rescue-volunteering") == "rescue_volunteering"
    assert normalize_label(None) is None


def test_prepare_humanitarian_merge_and_filter(tmp_path):
    cfg = _make_dataset(tmp_path)
    df, st = prepare_task("humanitarian", cfg["tasks"]["humanitarian"], tmp_path, cfg, verify=True)
    # Only informative images kept (i % 3 != 0 -> 4 of 6 per split)
    assert len(df) == 12 and st["dropped_not_informative"] == 6
    assert set(df["label"]) <= {"affected_people", "infrastructure_damage",
                                "rescue_volunteering_donation", "not_humanitarian"}
    assert df.groupby("image_id")["split"].nunique().max() == 1


def test_prepare_rejects_unknown_labels(tmp_path):
    cfg = _make_dataset(tmp_path)
    cfg["tasks"]["damage"]["label_map"].pop("mild_damage")
    with pytest.raises(ValueError, match="not in configs/data.yaml"):
        prepare_task("damage", cfg["tasks"]["damage"], tmp_path, cfg, verify=False)


def test_profile_runs(tmp_path):
    _make_dataset(tmp_path)
    md, summary = profile(tmp_path, verify_open=3, seed=0)
    assert "Leakage check" in md
    assert summary["tasks"]["damage"]["train"]["missing_image_files"] == 0
