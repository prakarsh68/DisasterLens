"""Torch-free tests for dataset helpers (row selection, class weights)."""

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from disasterlens.data.dataset import class_weights, select_rows


def _write_csv(root: Path, n_per_class=(6, 3, 1)) -> Path:
    """Synthetic processed CSV whose image_path uses the default data/raw/CrisisMMD prefix."""
    rows = []
    for lab_id, n in enumerate(n_per_class):
        for i in range(n):
            for split in ["train", "dev"]:
                iid = f"{split}_{lab_id}_{i}"
                rel = f"data_image/ev/1_1_2017/{iid}.jpg"
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (40 + i, 30), (lab_id * 80, 20, 20)).save(root / rel)
                rows.append({"image_id": iid, "image_path": f"data/raw/CrisisMMD/{rel}",
                             "label": f"c{lab_id}", "label_id": lab_id, "raw_label": f"c{lab_id}",
                             "event_name": "ev", "split": split})
    csv = root / "toy.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv


def test_class_weights_mean_one_and_cap():
    w = class_weights([100, 50, 25])
    assert sum(w) / len(w) == pytest.approx(1.0)
    assert w[0] < w[1] < w[2]
    capped = class_weights([10000, 1], cap=1.5)
    assert max(capped) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        class_weights([0, 0])


def test_select_rows_limit_round_robin(tmp_path):
    df = pd.read_csv(_write_csv(tmp_path))
    assert len(select_rows(df, "train")) == 10
    sub = select_rows(df, "train", limit=5)
    assert len(sub) == 5
    assert set(sub["label_id"]) == {0, 1, 2}  # every class present
    assert sub.equals(select_rows(df, "train", limit=5))  # deterministic



def test_to_rgb_composites_transparency_on_white():
    from disasterlens.data.transforms import to_rgb

    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    assert to_rgb(rgba).getpixel((0, 0)) == (255, 255, 255)
    assert to_rgb(Image.new("L", (4, 4), 7)).getpixel((0, 0)) == (7, 7, 7)



def test_filter_label_conf_only_touches_given_split():
    from disasterlens.data.dataset import filter_label_conf

    df = pd.DataFrame({"split": ["train", "train", "dev"], "label_conf": [0.34, 1.0, 0.34]})
    out, n = filter_label_conf(df, "train", "split", 0.5)
    assert n == 1 and out["split"].tolist() == ["train", "dev"]
    with pytest.raises(KeyError, match="label_conf"):
        filter_label_conf(df.drop(columns="label_conf"), "train", "split", 0.5)


def test_class_weights_power_softens() -> None:
    from disasterlens.data.dataset import class_weights

    full = class_weights([100, 400], power=1.0)
    soft = class_weights([100, 400], power=0.5)
    assert full[0] / full[1] == pytest.approx(4.0)
    assert soft[0] / soft[1] == pytest.approx(2.0)
    assert sum(soft) / 2 == pytest.approx(1.0)


def test_ordinal_soft_target() -> None:
    from disasterlens.data.dataset import ordinal_soft_target

    assert ordinal_soft_target(2, 1.0, 3) == [0.0, 0.0, 1.0]
    assert ordinal_soft_target(2, 0.8, 3) == pytest.approx([0.0, 0.2, 0.8])
    assert ordinal_soft_target(1, 0.6, 3) == pytest.approx([0.2, 0.6, 0.2])
    assert ordinal_soft_target(0, 0.3, 3) == pytest.approx([0.5, 0.5, 0.0])  # clipped to min_conf
    assert ordinal_soft_target(0, float("nan"), 3) == [1.0, 0.0, 0.0]
    assert ordinal_soft_target(0, 0.7, 1) == [1.0]
    with pytest.raises(ValueError):
        ordinal_soft_target(3, 1.0, 3)
