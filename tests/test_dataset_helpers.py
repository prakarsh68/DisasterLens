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
