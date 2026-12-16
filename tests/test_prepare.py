"""Tests for the M1 data scripts using a tiny fake CrisisMMD-shaped dataset."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

from disasterlens.data.inspect_data import profile
from disasterlens.data.io import load_records, normalize_label
from disasterlens.data.prepare import prepare_task

HUM = ["affected_individuals", "infrastructure_and_utility_damage", "not_humanitarian",
       "rescue_volunteering_or_donation_effort", "vehicle_damage", "other_relevant_information"]
DMG = ["little_or_no_damage", "mild_damage", "severe_damage"]


def _make_dataset(root: Path, jsonl: bool = False, hf_noise: bool = False) -> dict:
    """Create 3 splits x 6 images per task, with matching image files and annotation TSVs.

    The TSV image labels equal the intended labels. With `hf_noise`, the HF informative label of
    image index 1 is flipped (like CrisisMMD's text/image mix) so relabelling can be tested.
    """
    tsv_rows = []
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
            inf = "informative" if i % 3 else "not_informative"
            hf_inf = "not_informative" if (hf_noise and i == 1) else inf
            recs["informative"].append({**base, "label": hf_inf})
            tsv_rows.append({"tweet_id": iid[:4], "image_id": iid, "image_info": inf,
                             "text_info": "not_informative" if i == 2 else inf,
                             "image_human": HUM[i % len(HUM)], "text_human": HUM[i % len(HUM)],
                             "image_damage": DMG[i % 3], "image_path": rel,
                             "image_info_conf": 0.34 if i == 4 else 1.0,
                             "image_human_conf": 1.0, "image_damage_conf": 1.0})
            recs["humanitarian"].append({**base, "label": HUM[i % len(HUM)]})
            recs["damage"].append({**base, "label": DMG[i % 3]})
        for task, rows in recs.items():
            d = root / task
            d.mkdir(parents=True, exist_ok=True)
            if jsonl:
                (d / f"{split}.json").write_text("\n".join(json.dumps(r) for r in rows))
            else:
                (d / f"{split}.json").write_text(json.dumps(rows))
    ann = root / "files_individual_events"
    ann.mkdir(exist_ok=True)
    pd.DataFrame(tsv_rows).to_csv(ann / "fake_event_final_data.tsv", sep="\t", index=False)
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


def test_prepare_uses_image_annotation_not_hf_label(tmp_path):
    cfg = _make_dataset(tmp_path, hf_noise=True)
    df, st = prepare_task("informative", cfg["tasks"]["informative"], tmp_path, cfg, verify=False)
    assert st["label_source"] == "image_info" and st["relabelled_vs_hf"] == 3  # one per split
    row = df[df["image_id"] == "0001_0"].iloc[0]
    assert row["label"] == "informative"  # image annotation wins over the flipped HF label
    # text label differs for i == 2 -> labels_agree False there only
    assert (~df["labels_agree"]).sum() == 3
    assert not df.loc[df["image_id"] == "0002_0", "labels_agree"].iloc[0]


def test_prepare_drops_and_counts_missing_annotation(tmp_path):
    cfg = _make_dataset(tmp_path)
    tsv = tmp_path / "files_individual_events" / "fake_event_final_data.tsv"
    ann = pd.read_csv(tsv, sep="\t", dtype=str)
    ann[ann["image_id"] != "0003_0"].to_csv(tsv, sep="\t", index=False)
    from disasterlens.data.prepare import _read_annotations
    _read_annotations.cache_clear()
    df, st = prepare_task("damage", cfg["tasks"]["damage"], tmp_path, cfg, verify=False)
    assert st["missing_annotation"] == 1 and "0003_0" not in set(df["image_id"])
    _read_annotations.cache_clear()


def test_prepare_rejects_unknown_annotation_label(tmp_path):
    cfg = _make_dataset(tmp_path)
    tsv = tmp_path / "files_individual_events" / "fake_event_final_data.tsv"
    ann = pd.read_csv(tsv, sep="\t", dtype=str)
    ann.loc[0, "image_damage"] = "dont_know_or_cant_judge"
    ann.to_csv(tsv, sep="\t", index=False)
    from disasterlens.data.prepare import _read_annotations
    _read_annotations.cache_clear()
    with pytest.raises(ValueError, match="not in configs/data.yaml"):
        prepare_task("damage", cfg["tasks"]["damage"], tmp_path, cfg, verify=False)
    _read_annotations.cache_clear()


def test_flag_duplicates(tmp_path):
    from disasterlens.data.prepare import flag_duplicates
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(a)
    Image.new("RGB", (8, 8), (9, 9, 9)).save(b)
    df = pd.DataFrame({"image_path": [str(a), str(a), str(b)], "split": ["train", "test", "test"]})
    out = flag_duplicates(df)
    assert out["dup_in_train"].tolist() == [False, True, False]


def test_prepare_keeps_label_conf(tmp_path):
    cfg = _make_dataset(tmp_path)
    df, _ = prepare_task("informative", cfg["tasks"]["informative"], tmp_path, cfg, verify=False)
    assert df.loc[df["image_id"] == "0004_0", "label_conf"].iloc[0] == pytest.approx(0.34)
    assert df["label_conf"].notna().all()
