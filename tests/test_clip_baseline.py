"""CLIP zero-shot baseline: prompt building, scoring, CSV upsert and an end-to-end run (fake CLIP)."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import transforms

from disasterlens.models.clip_baseline import (
    class_prompts,
    run,
    text_classifier,
    update_csv,
    zero_shot_probs,
)

LABELS = ["informative", "not_informative"]


def test_class_prompts_order_and_validation():
    p = class_prompts(["a photo of {}.", "{}"], {"not_informative": ["a meme"],
                                                "informative": ["a flood", "a fire"]}, LABELS)
    assert p[0] == ["a photo of a flood.", "a photo of a fire.", "a flood", "a fire"]
    assert p[1] == ["a photo of a meme.", "a meme"]
    with pytest.raises(KeyError):
        class_prompts(["{}"], {"informative": ["x"]}, LABELS)


class FakeClip:
    """Text 'flood*' -> e0, anything else -> e1; image -> (red, blue) channel means."""

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.tensor([1.0, 0.0]) if t == 1 else torch.tensor([0.0, 1.0])
                            for t in tokens])

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([x[:, 0].mean((1, 2)), x[:, 2].mean((1, 2))], dim=1) + 1e-3


def fake_tokenize(texts: list[str]) -> torch.Tensor:
    return torch.tensor([1 if "flood" in t else 0 for t in texts])


def test_text_classifier_and_probs():
    text = text_classifier(FakeClip().encode_text, fake_tokenize,
                           [["flood"], ["meme", "selfie"]], torch.device("cpu"))
    assert torch.allclose(text, torch.eye(2))
    probs = zero_shot_probs(torch.tensor([[3.0, 0.1], [0.1, 2.0]]), text)
    assert probs.argmax(1).tolist() == [0, 1]
    assert torch.allclose(probs.sum(1), torch.ones(2))


def test_update_csv_upserts(tmp_path):
    path = tmp_path / "cmp.csv"
    base = {"task": "t", "split": "test", "model": "m"}
    update_csv(path, [{**base, "method": "clip_zero_shot", "macro_f1": 0.5}])
    update_csv(path, [{**base, "method": "clip_zero_shot", "macro_f1": 0.6},
                      {**base, "method": "finetuned", "macro_f1": 0.8}])
    df = pd.read_csv(path)
    assert len(df) == 2 and df["macro_f1"].tolist() == [0.8, 0.6]


def test_run_end_to_end_with_fake_clip(tmp_path):
    rows = []
    for i in range(8):
        lab = i % 2
        rel = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (32, 32), (220, 20, 20) if lab == 0 else (20, 20, 220)).save(rel)
        rows.append({"image_id": f"i{i}", "image_path": str(rel), "label": LABELS[lab],
                     "label_id": lab, "split": "test"})
    csv = tmp_path / "t.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    lm = tmp_path / "lm.json"
    lm.write_text(json.dumps({"labels": LABELS, "label_to_id": {k: i for i, k in enumerate(LABELS)}}))
    ckpt_dir = tmp_path / "models" / "informative" / "ft_run"
    (tmp_path / "pipe.yaml").write_text(f"model1: {(ckpt_dir / 'best.pt').as_posix()}\n")
    cfg = {"models": [{"name": "Fake", "pretrained": "none"}], "batch_size": 4, "num_workers": 0,
           "logit_scale": 100.0, "out_dir": str(tmp_path / "out"),
           "comparison_csv": str(tmp_path / "cmp.csv"), "runs_dir": str(tmp_path / "runs"), "pipeline_config": str(tmp_path / "pipe.yaml"),
           "templates": ["{}"],
           "tasks": {"informative": {"csv": str(csv), "label_map": str(lm), "pipeline_key": "model1",
                                     "classes": {"informative": ["flood"], "not_informative": ["meme"]}}}}

    def loader_fn(name, pretrained, device):
        return FakeClip(), transforms.Compose([transforms.Resize(16), transforms.ToTensor()]), fake_tokenize

    m = run("informative", "test", cfg, 0, torch.device("cpu"), loader_fn=loader_fn)
    assert m["macro_f1"] == 1.0 and m["n"] == 8
    out = Path(m["out_dir"])
    for f in ["metrics.json", "confusion_matrix.png", "classification_report.txt", "predictions.csv"]:
        assert (out / f).exists(), f
    cmp = pd.read_csv(tmp_path / "cmp.csv")
    assert cmp["method"].tolist() == ["clip_zero_shot"]  # no saved fine-tuned eval in tmp
