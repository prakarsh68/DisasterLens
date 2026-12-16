"""Tests for transforms and CrisisImageDataset on synthetic images (need torch/torchvision)."""

import pandas as pd
import pytest
from PIL import Image

from tests.test_dataset_helpers import _write_csv

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from disasterlens.data.dataset import CrisisImageDataset, make_loader
from disasterlens.data.transforms import build_transforms, resolve_mean_std


@pytest.mark.parametrize("train", [True, False])
def test_transforms_shape(train):
    tf = build_transforms(224, train=train)
    out = tf(Image.new("RGB", (500, 300), (10, 120, 200)))
    assert tuple(out.shape) == (3, 224, 224)


def test_train_transform_has_no_vertical_flip():
    from torchvision import transforms as T

    tf = build_transforms(224, train=True)
    assert not any(isinstance(t, T.RandomVerticalFlip) for t in tf.transforms)


def test_resolve_mean_std():
    class Fake:
        def __init__(self) -> None:
            self.pretrained_cfg = {"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)}

    assert resolve_mean_std(Fake()) == ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert resolve_mean_std(None)[0] == (0.485, 0.456, 0.406)


def test_dataset_and_loader(tmp_path):
    csv = _write_csv(tmp_path)
    tf = build_transforms(32, train=False)
    ds = CrisisImageDataset(csv, "train", tf, image_root=tmp_path)
    assert len(ds) == 10 and ds.class_counts() == [6, 3, 1]
    assert len(ds.image_ids) == 10 and ds.labels[0] == 0
    x, y = ds[0]
    assert tuple(x.shape) == (3, 32, 32) and isinstance(y, int)
    assert len(CrisisImageDataset(csv, "dev", tf, image_root=tmp_path, limit=4)) == 4

    for weighted in (False, True):
        loader = make_loader(ds, batch_size=4, train=True, num_workers=0, weighted_sampler=weighted)
        xb, yb = next(iter(loader))
        assert xb.shape[1:] == (3, 32, 32) and len(yb) == 4


def test_dataset_lodo_split_col_and_errors(tmp_path):
    csv = _write_csv(tmp_path)
    df = pd.read_csv(csv).assign(lodo_split=lambda d: d["split"])
    df.to_csv(tmp_path / "lodo.csv", index=False)
    ds = CrisisImageDataset(tmp_path / "lodo.csv", "dev", None, image_root=tmp_path,
                            split_col="lodo_split")
    assert len(ds) == 10
    with pytest.raises(ValueError, match="no rows"):
        CrisisImageDataset(csv, "test", None, image_root=tmp_path)



def test_train_transform_options():
    from torchvision import transforms as T

    no_flip = build_transforms(224, train=True, hflip=False, policy="trivial")
    kinds = [type(t) for t in no_flip.transforms]
    assert T.RandomHorizontalFlip not in kinds and T.TrivialAugmentWide in kinds
    assert tuple(no_flip(Image.new("RGB", (300, 200))).shape) == (3, 224, 224)
    with pytest.raises(ValueError, match="augment policy"):
        build_transforms(224, train=True, policy="mixup")
