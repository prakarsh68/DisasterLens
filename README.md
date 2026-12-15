# DisasterLens

AI triage of disaster images from social media (SDG 11.5, SDG 13).
Two-stage pipeline on pretrained models: informative filter -> humanitarian category + damage severity -> ranked dashboard.
Full plan: `docs/DisasterLens Project Plan.pdf`.

## Setup (Windows / PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Data
```powershell
pip install -U "huggingface_hub[cli]"
hf download QCRI/CrisisMMD --repo-type dataset --local-dir data/raw/CrisisMMD
```
Expect 7 event folders and ~18,082 images under `data/raw/CrisisMMD/data_image/`.
License: CC BY-NC-SA 4.0 (non-commercial research). Cite CrisisMMD (Alam et al., ICWSM 2018).

## M1: inspect and prepare
```powershell
python -m disasterlens.data.inspect_data     # -> reports/data_profile.md
python -m disasterlens.data.prepare          # -> data/processed/*.csv + label maps
pytest
```

## M1b: LODO splits
```powershell
python -m disasterlens.data.lodo             # -> data/processed/lodo/<task>/<event>.csv + reports/lodo_manifest.md
```

## M2: train and evaluate (Model 1)
Install PyTorch first (CUDA 12.8 for RTX 50xx, or CPU):
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
```powershell
# smoke test (CPU, ~1 min)
python -m disasterlens.models.train --config configs/model1_informative.yaml --limit 200 --epochs-override 1 --device cpu
# full training of one backbone / evaluation of a checkpoint
python -m disasterlens.models.train --config configs/model1_informative.yaml --backbone resnet50
python -m disasterlens.models.evaluate --checkpoint models/informative/<run>/best.pt --split test
# all backbones + reports/backbone_comparison.csv (GPU; see scripts/kaggle_setup.md)
python scripts/compare_backbones.py --config configs/model1_informative.yaml
```
