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
