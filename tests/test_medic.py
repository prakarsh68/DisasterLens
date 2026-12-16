"""MEDIC merge: hashing, label mapping and leakage removal on a tiny synthetic layout (no torch)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from disasterlens.data.medic import build, dhash, map_task, min_hamming

COLS = ["image_id", "event_name", "image_path", "damage_severity", "informative", "humanitarian",
        "disaster_types"]


def _pattern(seed: int, size=(64, 48)) -> Image.Image:
    """Smooth random image (like a photo, unlike pixel noise, its dHash survives resizing)."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (6, 8, 3), dtype=np.uint8))
    return small.resize(size, Image.BICUBIC)


def test_dhash_robust_to_resize_and_min_hamming():
    a, b = _pattern(1), _pattern(2)
    assert (dhash(a) ^ dhash(a.resize((128, 96)))).bit_count() <= 4
    assert (dhash(a) ^ dhash(b)).bit_count() > 10
    q = np.array([0b1011, 0], dtype=np.uint64)
    r = np.array([0b1000, 0b1111], dtype=np.uint64)
    assert min_hamming(q, r).tolist() == [1, 1]
    assert min_hamming(q, np.array([], dtype=np.uint64)).tolist() == [64, 64]


def test_map_task_require_and_unknown_labels():
    m = pd.DataFrame({"image_id": ["a", "b"], "file": ["x/a.jpg", "x/b.jpg"], "md5": ["1", "2"],
                      "source": ["s", "s"], "event_name": ["e", "e"], "medic_split": ["dev", "test"],
                      "humanitarian": ["infrastructure_and_utility_damage", "not_humanitarian"],
                      "damage_severity": ["mild", "little_or_none"]})
    tcfg = {"label_column": "damage_severity",
            "require": {"humanitarian": ["infrastructure_and_utility_damage"]},
            "label_map": {"little_or_none": "little_or_no_damage", "mild": "mild_damage",
                          "severe": "severe_damage"}}
    ids = {"little_or_no_damage": 0, "mild_damage": 1, "severe_damage": 2}
    out = map_task(m, tcfg, ids, {"train": "train", "dev": "train", "test": "medic_test"})
    assert out["image_id"].tolist() == ["a"] and out["label_id"].tolist() == [1]
    assert out["split"].tolist() == ["train"] and out["source"].tolist() == ["medic/s"]
    with pytest.raises(ValueError, match="unknown MEDIC labels"):
        map_task(m.assign(damage_severity="catastrophic"), {**tcfg, "require": {}}, ids, {})


def test_build_drops_excluded_sources_and_eval_duplicates(tmp_path):
    root, proc = tmp_path / "medic", tmp_path / "processed"
    (proc / "label_maps").mkdir(parents=True)
    cm_root = tmp_path / "raw"
    # CrisisMMD processed CSV: one train and one test image
    rows = []
    for i, split in enumerate(["train", "test"]):
        rel = f"img/c{i}.png"
        (cm_root / "img").mkdir(parents=True, exist_ok=True)
        _pattern(100 + i).save(cm_root / rel)
        rows.append({"image_id": f"c{i}", "image_path": f"data/raw/CrisisMMD/{rel}",
                     "label": "informative", "label_id": 0, "split": split})
    pd.DataFrame(rows).to_csv(proc / "informative.csv", index=False)
    labels = ["informative", "not_informative"]
    (proc / "label_maps" / "informative.json").write_text(
        json.dumps({"labels": labels, "label_to_id": {k: i for i, k in enumerate(labels)}}))
    # MEDIC: keep (new image), near-dup of CrisisMMD test (resized), excluded source, unreadable
    imgs = {"data/aidr/e/keep.png": _pattern(7),
            "data/aidr/e/near.png": _pattern(101).resize((128, 96)),
            "data/crisismmd/e/cm.png": _pattern(8)}
    for rel, im in imgs.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(root / rel)
    (root / "data/aidr/e/bad.png").write_bytes(b"not an image")
    tsv = pd.DataFrame([["x", "e", rel, "little_or_none", "informative", "not_humanitarian", "fire"]
                        for rel in [*imgs, "data/aidr/e/bad.png"]], columns=COLS)
    tsv.iloc[:2].to_csv(root / "train.tsv", sep="\t", index=False)
    tsv.iloc[2:].to_csv(root / "test.tsv", sep="\t", index=False)
    cfg = {"processed_dir": str(proc), "label_map_dir": str(proc / "label_maps"),
           "image_root": str(cm_root),
           "medic": {"root": str(root), "split_files": {"train": "train.tsv", "test": "test.tsv"},
                     "split_map": {"train": "train", "test": "medic_test"},
                     "exclude_sources": ["crisismmd"], "near_dup_max_hamming": 6,
                     "hash_workers": 0, "out_dir": str(tmp_path / "combined"),
                     "summary": str(tmp_path / "summary.md"),
                     "tasks": {"informative": {"label_column": "informative",
                                               "label_map": {"informative": "informative",
                                                             "not_informative": "not_informative"}}}}}
    stats = build(cfg)
    assert stats["after_source_exclusion"] == 3 and stats["unreadable"] == 1
    assert stats["dropped_as_eval_duplicates"] == 1
    out = pd.read_csv(tmp_path / "combined" / "informative.csv")
    medic = out[out["source"].str.startswith("medic")]
    assert medic["image_id"].tolist() == ["medic/aidr/e/keep"]
    assert (out["source"] == "crisismmd").sum() == 2 and Path(cfg["medic"]["summary"]).exists()
