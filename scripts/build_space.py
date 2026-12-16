"""Stage (and optionally upload) the Hugging Face Space for DisasterLens.

    python scripts/build_space.py                 # build outputs/hf_space (config: configs/deploy.yaml)
    python scripts/build_space.py --upload        # build, then push it to the Space (needs `hf auth login`)
    python scripts/build_space.py --upload-models # build, then push the fp16 weights + demo images to the
                                                  # public model repo the local backend downloads from

The staged folder is self-contained: code, configs, fp16 copies of the checkpoints named in
configs/pipeline.yaml (same relative paths, so no config changes), the face model, the demo images and
the Docker files from deploy/. Test it locally before uploading:
    docker build -t disasterlens outputs/hf_space
    docker run --rm -p 7860:7860 disasterlens      # then open http://localhost:7860
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import torch

from disasterlens.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]


def slim_checkpoint(ckpt: dict[str, Any], fp16: bool = True) -> dict[str, Any]:
    """Copy of a checkpoint for inference: floating-point weights in fp16 (if asked), metadata kept.
    `load_state_dict` copies values into the fp32 model, so loading needs no change."""
    sd = {k: (v.half() if fp16 and v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    return {**ckpt, "state_dict": sd}


def _stage_dir(cfg: dict) -> Path:
    """Staging folder; refuses anything outside outputs/ because it is deleted on every build."""
    stage = (ROOT / cfg["stage_dir"]).resolve()
    if (ROOT / "outputs").resolve() not in stage.parents:
        raise ValueError(f"stage_dir must be inside outputs/: {stage}")
    return stage


def _lf(path: Path) -> None:
    """Unix line endings for shell scripts (a CRLF start.sh fails inside the Linux container)."""
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def build(cfg: dict) -> Path:
    """Write the Space folder and return its path."""
    stage = _stage_dir(cfg)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    ignore = shutil.ignore_patterns(*cfg["ignore"])
    for d in cfg["copy_dirs"]:
        shutil.copytree(ROOT / d, stage / d, ignore=ignore)
    for f in cfg["copy_files"]:
        (stage / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, stage / f)
    pipeline = load_yaml(ROOT / cfg["pipeline_config"])
    for key in cfg["checkpoint_keys"]:
        rel = Path(pipeline[key])
        ckpt = torch.load(ROOT / rel, map_location="cpu", weights_only=True)
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        torch.save(slim_checkpoint(ckpt, bool(cfg["fp16"])), stage / rel)
        print(f"{key}: {rel} ({(stage / rel).stat().st_size / 2**20:.0f} MB)")
    demo = Path(load_yaml(ROOT / cfg["demo_dir_from"])["landing"]["demo_dir"])
    if (ROOT / demo).is_dir():
        shutil.copytree(ROOT / demo, stage / demo, ignore=ignore)
    else:
        print(f"no demo images at {demo}; the demo button will be hidden")
    for f in (ROOT / cfg["deploy_dir"]).iterdir():
        if f.name != cfg["model_card"]:
            shutil.copy2(f, stage / f.name)
    for sh in stage.glob("*.sh"):
        _lf(sh)
    total = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
    print(f"staged {stage} ({total / 2**20:.0f} MB)")
    return stage


def upload(stage: Path, cfg: dict) -> str:
    """Create the Space if needed and replace its contents with the staged folder."""
    from huggingface_hub import HfApi  # deploy-only dependency

    api = HfApi()
    api.create_repo(cfg["space_id"], repo_type="space", space_sdk="docker", private=bool(cfg["private"]),
                    exist_ok=True)
    api.upload_folder(folder_path=str(stage), repo_id=cfg["space_id"], repo_type="space",
                      commit_message="Deploy DisasterLens", delete_patterns=["*"])
    return f"https://huggingface.co/spaces/{cfg['space_id']}"


def model_repo_files(stage: Path, cfg: dict) -> list[str]:
    """Stage-relative POSIX paths that go to the model repo: the shipped checkpoints and the demo images."""
    pipeline = load_yaml(ROOT / cfg["pipeline_config"])
    files = [Path(pipeline[k]).as_posix() for k in cfg["checkpoint_keys"]]
    demo = Path(load_yaml(ROOT / cfg["demo_dir_from"])["landing"]["demo_dir"])
    files += sorted(p.relative_to(stage).as_posix() for p in (stage / demo).glob("*") if p.is_file())
    return files


def upload_models(stage: Path, cfg: dict) -> str:
    """Create the public model repo if needed and upload the weights, demo images and model card."""
    from huggingface_hub import HfApi

    api = HfApi()
    repo = cfg["models_repo"]
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=str(ROOT / cfg["deploy_dir"] / cfg["model_card"]), path_in_repo="README.md",
                    repo_id=repo, commit_message="Model card")
    api.upload_folder(folder_path=str(stage), repo_id=repo, allow_patterns=model_repo_files(stage, cfg),
                      commit_message="DisasterLens fp16 weights and demo images")
    return f"https://huggingface.co/{repo}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/deploy.yaml")
    ap.add_argument("--upload", action="store_true", help="push the staged folder to the Space")
    ap.add_argument("--upload-models", action="store_true", help="push weights + demo images to the model repo")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / args.config)
    stage = build(cfg)
    if args.upload_models:
        print("Model repo:", upload_models(stage, cfg))
    if args.upload:
        print("Space:", upload(stage, cfg))


if __name__ == "__main__":
    main()
