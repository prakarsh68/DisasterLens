"""Tests for utils: config merge/overrides, path remapping, run names, seeding."""

import random
from datetime import datetime
from pathlib import Path

import pytest

from disasterlens.utils.config import apply_overrides, load_yaml, merge
from disasterlens.utils.paths import remap_image_path, run_name
from disasterlens.utils.seed import set_seed


def test_merge_is_deep_and_non_mutating():
    base = {"phase2": {"epochs": 15, "lr_head": 1e-3}, "seed": 42}
    out = merge(base, {"phase2": {"epochs": 25}, "weighted_sampler": True})
    assert out == {"phase2": {"epochs": 25, "lr_head": 1e-3}, "seed": 42, "weighted_sampler": True}
    assert base["phase2"]["epochs"] == 15


def test_apply_overrides_parses_types():
    cfg = apply_overrides({"phase2": {"lr_backbone": 1e-4}},
                          ["phase2.lr_backbone=5e-5", "amp=false", "batch_size=16", "new.key=abc"])
    assert cfg["phase2"]["lr_backbone"] == pytest.approx(5e-5)
    assert cfg["amp"] is False and cfg["batch_size"] == 16 and cfg["new"]["key"] == "abc"
    with pytest.raises(ValueError):
        apply_overrides({}, ["no_equals_sign"])


def test_load_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: {b: 1}\n")
    assert load_yaml(p) == {"a": {"b": 1}}
    (tmp_path / "empty.yaml").write_text("")
    assert load_yaml(tmp_path / "empty.yaml") == {}


@pytest.mark.parametrize("src", [
    "data/raw/CrisisMMD/data_image/ev/1_1_2017/x.jpg",
    "data\\raw\\CrisisMMD\\data_image\\ev\\1_1_2017\\x.jpg",
    "./data/raw/CrisisMMD/data_image/ev/1_1_2017/x.jpg",
])
def test_remap_kaggle_root(src):
    out = remap_image_path(src, "/kaggle/input/crisismmd/CrisisMMD")
    assert out.as_posix() == "/kaggle/input/crisismmd/CrisisMMD/data_image/ev/1_1_2017/x.jpg"


def test_remap_windows_root_and_noops():
    out = remap_image_path("data/raw/CrisisMMD/data_image/a.jpg", "D:\\datasets\\CrisisMMD\\")
    assert out == Path("D:/datasets/CrisisMMD/data_image/a.jpg")
    assert remap_image_path("data/raw/CrisisMMD/a.jpg", None) == Path("data/raw/CrisisMMD/a.jpg")
    # A path that does not start with the default root is untouched (no partial-prefix match).
    assert remap_image_path("data/raw/CrisisMMD2/a.jpg", "/x") == Path("data/raw/CrisisMMD2/a.jpg")


def test_run_name():
    assert run_name("damage", "resnet50", datetime(2026, 1, 2, 3, 4)) == "damage_resnet50_20260102-0304"


def test_set_seed_reproducible():
    set_seed(7)
    a = random.random()
    set_seed(7)
    assert random.random() == a
