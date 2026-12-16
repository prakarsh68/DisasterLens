"""M4 tests: predictor contract, Grad-CAM, threshold tuning and pipeline evaluation on tiny
untrained resnet18 checkpoints (CPU, no real data)."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_grad_cam")

from disasterlens.models import factory
from disasterlens.pipeline import evaluate_pipeline
from disasterlens.pipeline.gradcam import compute_cam, crop_box, overlay, target_layer_for
from disasterlens.pipeline.predict import Predictor, list_images, summarize
from disasterlens.pipeline.tune_threshold import (
    choose_threshold,
    set_threshold_line,
    threshold_table,
)

L1 = ["informative", "not_informative"]
L2A = ["affected_people", "infrastructure_damage", "not_humanitarian",
       "rescue_volunteering_donation"]
L2B = ["little_or_no_damage", "mild_damage", "severe_damage"]
IMG = 64


def _ckpt(path: Path, labels: list[str], bias: list[float] | None = None,
          config: dict | None = None) -> Path:
    """Untrained resnet18; with `bias`, the head outputs constant logits (deterministic probs)."""
    torch.manual_seed(0)
    model = factory.create_model("resnet18", len(labels), pretrained=False)
    if bias is not None:
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.bias.copy_(torch.tensor(bias))
    lm = {"labels": labels, "label_to_id": {k: i for i, k in enumerate(labels)}}
    data = {"img_size": IMG, "mean": [0.5] * 3, "std": [0.5] * 3}
    return factory.save_checkpoint(path, model, "resnet18", lm, data, config or {}, {})


def _pipeline_cfg(tmp: Path, inf_bias: list[float], name: str = "pipeline.yaml",
                  extra: dict | None = None) -> Path:
    pcfg = yaml.safe_load(Path("configs/priority.yaml").read_text())
    (tmp / "priority.yaml").write_text(yaml.safe_dump(pcfg))
    cfg = {"device": "cpu", "informative_threshold": 0.5,
           "model1": str(_ckpt(tmp / f"m1_{name}.pt", L1, inf_bias, extra)),
           "model2a": str(_ckpt(tmp / "m2a.pt", L2A, None, extra)),
           "model2b": str(_ckpt(tmp / "m2b.pt", L2B, None, extra)),
           "gradcam": {"enabled": True, "targets": ["model2a", "model2b"]},
           "priority_config": str(tmp / "priority.yaml"), "informative_label": "informative",
           "image_extensions": [".jpg", ".png"], "eval_out_dir": str(tmp / "eval")}
    path = tmp / name
    path.write_text(yaml.safe_dump(cfg))
    return path


def _img(color=(120, 30, 200), size=(80, 60)) -> Image.Image:
    return Image.new("RGB", size, color)


def _decode_png(b64: str) -> Image.Image:
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert im.format == "PNG"
    return im


def test_predict_contract_informative(tmp_path):
    pred = Predictor(_pipeline_cfg(tmp_path, [3.0, -3.0]))
    r = pred.predict(_img(), image_id="a", with_gradcam=True)
    assert list(r) == ["image_id", "informative", "humanitarian", "severity", "priority",
                       "needs_review", "gradcam"]
    assert r["image_id"] == "a" and r["informative"]["label"] == "informative"
    assert 0.99 < r["informative"]["confidence"] <= 1
    assert set(r["humanitarian"]) == {"label", "confidence", "probs"}
    assert set(r["humanitarian"]["probs"]) == set(L2A)
    assert set(r["severity"]) == {"label", "confidence", "probs", "score"}
    assert 0 <= r["severity"]["score"] <= 1
    assert isinstance(r["priority"], int) and 0 <= r["priority"] <= 100
    assert isinstance(r["needs_review"], bool)
    assert set(r["gradcam"]) == {"humanitarian", "severity"}
    for b64 in r["gradcam"].values():
        assert _decode_png(b64).size == (80, 60)  # overlay has the input image's size
    json.dumps(r)  # JSON-serialisable


def test_predict_accepts_bytes_and_paths(tmp_path):
    pred = Predictor(_pipeline_cfg(tmp_path, [3.0, -3.0]))
    buf = io.BytesIO()
    _img().save(buf, format="PNG")
    p = tmp_path / "x.png"
    _img().save(p)
    a = pred.predict(buf.getvalue(), with_gradcam=False)
    b = pred.predict(p, with_gradcam=False)
    assert a["image_id"] == "image" and b["image_id"] == "x"
    assert a["priority"] == b["priority"] and a["gradcam"] is None


def test_non_informative_path_returns_nulls(tmp_path):
    pred = Predictor(_pipeline_cfg(tmp_path, [-3.0, 3.0]))
    r = pred.predict(_img(), image_id="b")
    assert r["informative"]["label"] == "not_informative"
    assert r["humanitarian"] is None and r["severity"] is None and r["gradcam"] is None
    assert r["priority"] == 0 and r["needs_review"] is False


def test_batch_sorted_by_priority_with_summary(tmp_path):
    pred = Predictor(_pipeline_cfg(tmp_path, [3.0, -3.0]))
    imgs = [_img((i * 40, 255 - i * 40, 90)) for i in range(5)]
    out = pred.predict_batch(imgs, [f"i{i}" for i in range(5)])
    pr = [r["priority"] for r in out["results"]]
    assert pr == sorted(pr, reverse=True)
    s = out["summary"]
    assert set(s) == {"total", "informative", "not_informative", "by_category", "by_severity",
                      "needs_review"}
    assert s["total"] == 5 and s["informative"] == 5 and sum(s["by_category"].values()) == 5
    assert all(r["gradcam"] is None for r in out["results"])  # off by default in batches


def test_summarize_counts_severity_only_for_severity_categories():
    pcfg = {"severity_categories": ["infrastructure_damage"]}
    sev = {"label": "severe_damage"}
    rs = [{"humanitarian": {"label": "infrastructure_damage"}, "severity": sev, "needs_review": True},
          {"humanitarian": {"label": "affected_people"}, "severity": sev, "needs_review": False},
          {"humanitarian": None, "severity": None, "needs_review": False}]
    s = summarize(rs, pcfg)
    assert s["by_severity"] == {"severe_damage": 1} and s["needs_review"] == 1
    assert s["informative"] == 2 and s["not_informative"] == 1


def test_list_images(tmp_path):
    for n in ["b.jpg", "a.PNG", "c.txt"]:
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in list_images(tmp_path, [".jpg", ".png"])] == ["a.PNG", "b.jpg"]
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path / "missing", [".jpg"])


def test_gradcam_helpers():
    assert crop_box(256, 256, 224) == (16, 16, 240, 240)
    left, top, right, bottom = crop_box(1000, 500, 224)
    # short side 500 -> 256 px, so the 224 px crop spans 437.5 original px, centred
    assert (top, bottom) == (31, 469) and right - left == pytest.approx(438, abs=1)
    out = overlay(_img(size=(100, 50)), np.random.default_rng(0).random((7, 7)), img_size=224)
    assert out.size == (100, 50)
    cam = np.random.default_rng(0).random((7, 7))
    assert overlay(_img(size=(1000, 500)), cam, 224, max_side=640).size == (640, 320)
    assert overlay(_img(size=(100, 50)), cam, 224, max_side=640).size == (100, 50)  # never upscaled
    with pytest.raises(ValueError):
        target_layer_for(torch.nn.Linear(2, 2), "mystery_net")


@pytest.mark.parametrize("backbone,size", [("resnet18", 64), ("vit_tiny_patch16_224", 32)])
def test_compute_cam_leaves_no_weight_gradients(backbone, size):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    from disasterlens.pipeline.gradcam import vit_reshape_transform

    torch.manual_seed(0)
    kw = {"img_size": size} if "vit" in backbone else {}
    model = factory.create_model(backbone, 3, pretrained=False, **kw).eval()
    x = torch.randn(1, 3, size, size)
    reshape = vit_reshape_transform(model) if "vit" in backbone else None
    with GradCAM(model=model, target_layers=[target_layer_for(model, backbone)], reshape_transform=reshape) as cam:
        reference = np.clip(np.nan_to_num(cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]), 0, 1)
    model.zero_grad(set_to_none=True)
    out = compute_cam(model, backbone, x, 1)
    np.testing.assert_allclose(out, reference, atol=1e-5)  # same map as with weight gradients
    assert all(p.grad is None for p in model.parameters())  # nothing left behind
    assert all(p.requires_grad for p in model.parameters()) and not x.requires_grad


def test_threshold_tuning_rule():
    p = np.array([0.9, 0.8, 0.6, 0.4, 0.3, 0.2, 0.7, 0.1])
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    t = threshold_table(p, y, step=0.1)
    best = choose_threshold(t, 0.75)
    row = t.loc[np.isclose(t["threshold"], best)].iloc[0]
    assert row["recall_informative"] >= 0.75
    assert row["macro_f1"] == t[t["recall_informative"] >= 0.75]["macro_f1"].max()
    with pytest.raises(ValueError):
        choose_threshold(t.assign(recall_informative=0.0), 0.9)
    text = "a: 1\ninformative_threshold: 0.5   # old\nb: 2\n"
    assert set_threshold_line(text, 0.47, "new") == "a: 1\ninformative_threshold: 0.47   # new\nb: 2\n"


def test_stage2_metrics_strict_vs_conditional():
    true = pd.Series(["a", "a", "b", "b"])
    pred = pd.Series(["a", "b", "b", "b"])
    passed = pd.Series([True, True, True, False])
    m = evaluate_pipeline.stage2_metrics(true, pred, passed, ["a", "b"])
    assert m["coverage"] == 0.75 and m["conditional"]["n"] == 3
    assert m["strict"]["accuracy"] == 0.5  # filtered row counts as an error
    assert m["strict"]["per_class_recall"] == {"a": 0.5, "b": 0.5}
    empty = evaluate_pipeline.stage2_metrics(true[:0], pred[:0], passed[:0], ["a", "b"])
    assert empty["n"] == 0 and empty["strict"]["macro_f1"] is None


def test_evaluate_pipeline_end_to_end(tmp_path):
    rows = {"informative": [], "humanitarian": [], "damage": []}
    (tmp_path / "img").mkdir()
    for i in range(12):
        iid = f"img{i}"
        Image.new("RGB", (40, 30), (i * 20, 50, 200 - i * 10)).save(tmp_path / "img" / f"{iid}.jpg")
        base = {"image_id": iid, "image_path": f"data/raw/CrisisMMD/img/{iid}.jpg", "split": "test" if i < 8 else "train"}
        rows["informative"].append({**base, "label": L1[i % 2 == 1 and i > 5]})
        rows["humanitarian"].append({**base, "label": L2A[i % 4]})
        if i % 4 == 1:
            rows["damage"].append({**base, "label": L2B[i % 3]})
    cfgs = {}
    for task, r in rows.items():
        csv = tmp_path / f"{task}.csv"
        pd.DataFrame(r).to_csv(csv, index=False)
        cfgs[task] = {"csv": str(csv), "image_root": str(tmp_path), "split_col": "split"}
    path = _pipeline_cfg(tmp_path, [0.5, 0.0], extra=cfgs["informative"])
    cfg = yaml.safe_load(path.read_text())
    cfg["model2a"] = str(_ckpt(tmp_path / "e2a.pt", L2A, None, cfgs["humanitarian"]))
    cfg["model2b"] = str(_ckpt(tmp_path / "e2b.pt", L2B, None, cfgs["damage"]))
    path.write_text(yaml.safe_dump(cfg))

    m = evaluate_pipeline.run(path, split="test", device="cpu", num_workers=0)
    out = Path(cfg["eval_out_dir"])
    for f in ["metrics.json", "summary.md", "predictions_test.csv", "predictions_damage_test.csv"]:
        assert (out / f).exists(), f
    assert set(m["standalone"]) == {"model1_informative", "model2a_humanitarian",
                                    "model2b_severity"}
    assert m["end_to_end"]["humanitarian"]["all"]["n"] == 8
    assert m["end_to_end"]["humanitarian"]["clean"]["n"] == 8  # same split in every toy CSV
    assert -1 <= m["priority"]["spearman_vs_reference"] <= 1 or np.isnan(
        m["priority"]["spearman_vs_reference"])
