"""Streamlit Community Cloud entry point: the normal dashboard with the models running in-process.

On share.streamlit.io choose this file as the main file (and Python 3.11). Dependencies come from
cloud/requirements.txt (CPU-only PyTorch). On the first start the fp16 checkpoints and demo images are
downloaded from the Hugging Face model repo in configs/dashboard.yaml -> local_backend.models_repo.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))  # the package is not pip-installed on Community Cloud
    os.chdir(ROOT)  # configs/ and models/ paths are relative to the repo root
    os.environ.setdefault("DISASTERLENS_BACKEND", "local")
    os.environ.setdefault("DISASTERLENS_DEVICE", "cpu")
    runpy.run_path(str(ROOT / "app" / "streamlit_app.py"), run_name="__main__")
