"""Tests for LODO split construction (pure pandas, synthetic rows)."""

import pandas as pd
import pytest

from disasterlens.data.lodo import build_task, check_split, make_lodo_split

LABELS = ["a", "b"]


def _df(n_per: int = 30) -> pd.DataFrame:
    rows = []
    for ev in ["ev1", "ev2", "ev3"]:
        for split in ["train", "dev", "test"]:
            for i in range(n_per):
                lab = LABELS[i % 2]
                rows.append({"image_id": f"{ev}_{split}_{i}", "image_path": f"p/{ev}/{i}.jpg",
                             "label": lab, "label_id": LABELS.index(lab), "raw_label": lab,
                             "event_name": ev, "split": split})
    return pd.DataFrame(rows)


def test_lodo_holds_out_event():
    df = _df()
    out = make_lodo_split(df, "ev2")
    trdev = out[out["lodo_split"].isin(["train", "dev"])]
    test = out[out["lodo_split"] == "test"]
    assert "ev2" not in set(trdev["event_name"])
    assert set(test["event_name"]) == {"ev2"}
    # test = every ev2 row from every official split
    assert len(test) == (df["event_name"] == "ev2").sum()
    # train/dev keep their official split membership (no reshuffling)
    assert (out.loc[out["lodo_split"] == "train", "split"] == "train").all()
    assert (out.loc[out["lodo_split"] == "dev", "split"] == "dev").all()
    assert out["image_id"].is_unique


def test_check_split_skips_small_or_missing_class():
    df = _df(n_per=10)
    split = make_lodo_split(df, "ev1")  # test = 30 rows
    ok, reason, _ = check_split(split, LABELS, min_test_rows=50, require_all_classes=True)
    assert not ok and "< 50" in reason
    one_class = split[~((split["lodo_split"] == "test") & (split["label"] == "b"))]
    ok, reason, missing = check_split(one_class, LABELS, min_test_rows=1, require_all_classes=True)
    assert not ok and missing == ["b"]


def test_build_task_writes_and_skips(tmp_path):
    df = _df()
    res = build_task("toy", df, LABELS, ["ev1", "ev3"], tmp_path,
                     {"min_test_rows": 50, "require_all_classes": True})
    assert all(not r.skipped for r in res)  # 90 test rows each
    written = pd.read_csv(tmp_path / "toy" / "ev1.csv")
    assert set(written["lodo_split"]) == {"train", "dev", "test"}
    with pytest.warns(UserWarning, match="LODO skip"):
        res = build_task("toy", df, LABELS, ["ev1"], tmp_path / "x", {"min_test_rows": 100})
    assert res[0].skipped and not (tmp_path / "x" / "toy" / "ev1.csv").exists()


def test_build_task_unknown_event_raises(tmp_path):
    with pytest.raises(ValueError, match="not in data"):
        build_task("toy", _df(), LABELS, ["nope"], tmp_path, {})
