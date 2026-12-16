"""Deployment helpers: fp16 checkpoint slimming loads back into the model; staging stays in outputs/."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_space", ROOT / "scripts" / "build_space.py")
build_space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_space)


def test_slim_checkpoint_halves_floats_and_loads():
    model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
    ckpt = {"state_dict": model.state_dict(), "backbone": "x", "label_map": {"labels": ["a", "b", "c"]}}
    slim = build_space.slim_checkpoint(ckpt)
    assert slim["state_dict"]["0.weight"].dtype == torch.float16
    assert slim["state_dict"]["1.num_batches_tracked"].dtype == torch.int64  # integers untouched
    assert slim["backbone"] == "x" and slim["label_map"] == ckpt["label_map"]
    fresh = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
    fresh.load_state_dict(slim["state_dict"])
    assert fresh[0].weight.dtype == torch.float32
    assert torch.allclose(fresh[0].weight, model[0].weight, atol=1e-3)
    assert build_space.slim_checkpoint(ckpt, fp16=False)["state_dict"]["0.weight"].dtype == torch.float32


def test_stage_dir_must_be_inside_outputs():
    assert build_space._stage_dir({"stage_dir": "outputs/hf_space"}).name == "hf_space"
    with pytest.raises(ValueError):
        build_space._stage_dir({"stage_dir": "src"})


def test_deploy_files_present():
    cfg = build_space.load_yaml(ROOT / "configs" / "deploy.yaml")
    deploy = ROOT / cfg["deploy_dir"]
    for name in ("Dockerfile", "start.sh", "requirements.txt", "README.md"):
        assert (deploy / name).is_file()
    card = (deploy / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in card and "app_port: 7860" in card and "cc-by-nc-sa-4.0" in card
    assert "7860" in (deploy / "start.sh").read_text(encoding="utf-8")
