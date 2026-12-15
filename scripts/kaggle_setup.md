# Training on Kaggle (GPU)

The repo code is the single source of truth: the notebook `notebooks/kaggle_train.ipynb` only calls
package CLIs. **Push your latest commits first** â€” Kaggle clones from GitHub.

## 1. Notebook settings
- Accelerator: **GPU T4 x2** (or T4). Prefer T4 over P100: recent PyTorch CUDA 12.x builds no longer
  support the P100 (sm_60). Use Kaggle's preinstalled torch; do **not** reinstall it.
- Internet: **On**.
- If `QCRI/CrisisMMD` asks for authentication, add a Kaggle secret `HF_TOKEN` (Add-ons â†’ Secrets).

## 2. Setup (one cell each)
```bash
!git clone https://github.com/prakarsh68/DisasterLens.git /kaggle/working/DisasterLens
%cd /kaggle/working/DisasterLens
!pip install -q -e . "timm>=1.0,<2" "scikit-learn>=1.4,<2" "matplotlib>=3.8,<4"
```
```python
from huggingface_hub import snapshot_download
snapshot_download("QCRI/CrisisMMD", repo_type="dataset", local_dir="data/raw/CrisisMMD")  # ~1.9 GB
```
```bash
!python -m disasterlens.data.prepare        # ~1 min, recreates data/processed/*.csv
!python -m disasterlens.data.lodo           # LODO splits (needed later for M7)
```
Downloading into `data/raw/CrisisMMD` inside the repo means **no path remapping** is needed.
Alternative: attach the images as a Kaggle Dataset and pass
`--image-root /kaggle/input/<dataset>/CrisisMMD` (CSV paths are remapped automatically).

## 3. Smoke test (1â€“2 min) â€” always first
```bash
!python scripts/compare_backbones.py --config configs/model1_informative.yaml \
    --limit 200 --epochs-override 1 --skip-latency \
    --set num_workers=4 reports_dir=outputs/smoke/reports models_dir=outputs/smoke/models \
    --out outputs/smoke/backbone_comparison.csv
```

## 4. Full run: Model 1 backbone comparison
```bash
!python scripts/compare_backbones.py --config configs/model1_informative.yaml --set num_workers=4
```
Trains efficientnet_b0, resnet50, vit_small_patch16_224 (2 head-only + up to 15 fine-tune epochs each,
early stopping), evaluates dev + test, measures CPU latency, updates `reports/backbone_comparison.csv`
and prints `SELECTED informative: ...`.

## 5. Download results
```bash
!zip -qr /kaggle/working/model1_results.zip models reports/runs reports/backbone_comparison.csv
```
Download `model1_results.zip` from the Output panel and unzip it at the repo root on your machine
(it creates `models/informative/<run>/` and `reports/runs/<run>/`).

M3 and M7 reuse the same setup cells; only the training command changes.
