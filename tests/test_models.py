"""M2 tests: factory, metrics, selection, config resolution, and a CPU smoke train + evaluate."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from disasterlens.models import factory
from disasterlens.models.evaluate import evaluate
from disasterlens.models.metrics import compute_metrics, plot_confusion_matrix
from disasterlens.models.selection import select_backbone
from disasterlens.models.train import cosine_with_warmup, resolve_config, run

LABELS = ["informative", "not_informative"]


def test_factory_resnet18_output_and_freeze():
    model = factory.create_model("resnet18", 3, pretrained=False)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 3)
    factory.freeze_backbone(model)
    head = {id(p) for p in factory.head_parameters(model)}
    assert all(p.requires_grad == (id(p) in head) for p in model.parameters())
    factory.unfreeze_all(model)
    assert all(p.requires_grad for p in model.parameters())
    groups = factory.param_groups(model, 1e-4, 1e-3, 0.05)
    n = sum(len(g["params"]) for g in groups)
    assert n == len(list(model.parameters())) and groups[1]["lr"] == 1e-3
    dc = factory.get_data_config(model, 128)
    assert dc["img_size"] == 128 and len(dc["mean"]) == 3


def test_metrics_toy(tmp_path):
    m = compute_metrics([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["per_class"]["b"]["recall"] == 1.0 and m["per_class"]["c"]["support"] == 1
    # F1: a=0.5, b=0.8, c=0 -> macro 0.4333
    assert m["macro_f1"] == pytest.approx((0.5 + 0.8 + 0.0) / 3)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert plot_confusion_matrix(m["confusion_matrix"], ["a", "b", "c"], tmp_path / "cm.png").exists()


def test_cosine_with_warmup_shape():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = cosine_with_warmup(opt, total_steps=10, warmup_steps=2)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.5) and lrs[1] == pytest.approx(1.0)
    assert lrs[-1] < 0.1 and all(a >= b for a, b in pairwise(lrs[1:]))


def test_select_backbone_constraint_and_tiebreak():
    rows = [
        {"backbone": "a", "dev_macro_f1": 0.85, "dev_recall_informative": 0.85},
        {"backbone": "b", "dev_macro_f1": 0.80, "dev_recall_informative": 0.93},
    ]
    sel = {"metric": "dev_macro_f1", "constraint": {"recall_class": "informative", "min_value": 0.9}}
    assert select_backbone(rows, sel)["backbone"] == "b"
    sel["constraint"]["min_value"] = 0.99
    with pytest.warns(UserWarning):
        chosen = select_backbone(rows, sel)
    assert chosen["backbone"] == "a"
    tie = [{"backbone": "x", "dev_macro_f1": 0.7001, "dev_recall_severe_damage": 0.8},
           {"backbone": "y", "dev_macro_f1": 0.7004, "dev_recall_severe_damage": 0.9}]
    assert select_backbone(tie, {"tie_break": {"recall_class": "severe_damage"}})["backbone"] == "y"


def _toy_task(root: Path, n: int = 12) -> tuple[Path, Path]:
    """24-ish synthetic images (2 classes, train + dev) plus a CSV and label map."""
    rows = []
    for split in ["train", "dev", "test"]:
        for i in range(n):
            lab = i % 2
            iid = f"{split}_{i}"
            rel = f"data_image/ev/{iid}.jpg"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (48, 40), (200 * lab, 60, 100)).save(root / rel)
            rows.append({"image_id": iid, "image_path": f"data/raw/CrisisMMD/{rel}",
                         "label": LABELS[lab], "label_id": lab, "raw_label": LABELS[lab],
                         "event_name": "ev", "split": split})
    csv = root / "toy.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    lm = root / "lm.json"
    lm.write_text(json.dumps({"labels": LABELS, "label_to_id": {k: i for i, k in enumerate(LABELS)}}))
    return csv, lm


def _args(tmp_path: Path, task_cfg: Path, **kw) -> argparse.Namespace:
    base = {"config": str(task_cfg), "base_config": "configs/train_base.yaml", "limit": None,
            "epochs_override": 1, "image_root": str(tmp_path), "device": "cpu",
            "no_pretrained": True, "backbone": "resnet18",
            "overrides": [f"models_dir={tmp_path / 'models'}", f"reports_dir={tmp_path / 'reports'}",
                          "num_workers=0", "batch_size=8", "img_size=64"]}
    base.update(kw)
    return argparse.Namespace(**base)


def test_resolve_config_overrides(tmp_path):
    csv, lm = _toy_task(tmp_path)
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump({"task": "toy", "csv": str(csv), "label_map": str(lm),
                                    "default_backbone": "resnet50", "phase2": {"epochs": 25}}))
    cfg = resolve_config(_args(tmp_path, task, epochs_override=None, backbone=None))
    assert cfg["backbone"] == "resnet50" and cfg["phase2"]["epochs"] == 25
    assert cfg["phase2"]["lr_head"] == 1e-3  # inherited from train_base
    cfg = resolve_config(_args(tmp_path, task))
    assert cfg["phase1"]["epochs"] == 1 and cfg["phase2"]["epochs"] == 1
    assert cfg["pretrained"] is False and cfg["batch_size"] == 8


def test_smoke_train_and_evaluate(tmp_path):
    csv, lm = _toy_task(tmp_path)
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump({"task": "toy", "csv": str(csv), "label_map": str(lm),
                                    "default_backbone": "resnet18"}))
    cfg = resolve_config(_args(tmp_path, task))
    cfg["run_name"] = "toy_run"
    res = run(cfg)

    run_dir = tmp_path / "reports" / "toy_run"
    for f in ["metrics.json", "history.csv", "config.yaml", "confusion_matrix.png",
              "classification_report.txt", "git_commit.txt"]:
        assert (run_dir / f).exists(), f
    assert len(pd.read_csv(run_dir / "history.csv")) == 2  # 1 epoch phase 1 + 1 epoch phase 2
    ckpt_path = tmp_path / "models" / "toy" / "toy_run" / "best.pt"
    assert Path(res["checkpoint"]) == ckpt_path and ckpt_path.exists()
    ckpt = torch.load(ckpt_path, weights_only=True)
    assert {"state_dict", "backbone", "num_classes", "label_map", "img_size", "mean", "std",
            "config", "metrics"} <= set(ckpt)
    assert ckpt["num_classes"] == 2 and ckpt["img_size"] == 64

    m = evaluate(ckpt_path, "test", device="cpu", num_workers=0)
    out = Path(m["out_dir"])
    assert out == run_dir / "eval_test"
    pred = pd.read_csv(out / "predictions.csv")
    assert list(pred.columns) == ["image_id", "true", "pred", "confidence",
                                  "prob_informative", "prob_not_informative"]
    assert len(pred) == 12 and 0 <= m["macro_f1"] <= 1


@pytest.mark.parametrize("backbone", ["efficientnet_b0", "resnet18"])
def test_head_init_gives_unbiased_start(backbone):
    """Regression: timm's goog init made a 2-class EfficientNet head start at logits ~±8."""
    torch.manual_seed(0)
    model = factory.create_model(backbone, 2, pretrained=False).eval()
    head = factory.head_parameters(model)
    assert float(head[0].detach().std()) < 0.02 and float(head[1].detach().abs().max()) == 0.0
