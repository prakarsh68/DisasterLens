# CLAUDE.md — DisasterLens

Project: DisasterLens, a two-stage disaster image triage system (see `docs/DisasterLens Project Plan.pdf`).
Model 1 = informative filter, Model 2A = humanitarian category (4 merged classes), Model 2B = damage severity.
Dataset: CrisisMMD v2.0 from Hugging Face (`QCRI/CrisisMMD`), downloaded to `data/raw/CrisisMMD/`.

## Current state
- M0 scaffold exists: `.gitignore`, `pyproject.toml`, `requirements.txt`, `configs/data.yaml`.
- M1 scripts exist and are tested on fake data:
  - `python -m disasterlens.data.inspect_data` -> `reports/data_profile.md` (+ `.json`)
  - `python -m disasterlens.data.prepare` -> `data/processed/<task>.csv`, `data/processed/label_maps/`, `reports/prepare_summary.md`
- Next: run both on the real data, review the reports, then build `lodo.py` and `dataset.py` (rest of M1).

## Working rules
- Work milestone by milestone (M0 -> M8). Finish and test one before starting the next.
- Before changing data code, run `inspect_data` and read `reports/data_profile.md`. Build label maps from
  the real JSON values; never assume label strings. Unknown labels must raise, not be silently dropped.
- Everything configurable lives in `configs/*.yaml`. No hard-coded paths, labels or hyperparameters.
- One generic trainer (`models/train.py`) drives all three models via config.
- Never reshuffle the official CrisisMMD train/dev/test split. LODO splits are separate files.
- Never commit `data/`, `models/`, `outputs/` or `*.pt`. Keep `.gitignore` up to date.
- Write a pytest test for every data transform, the priority function, the pipeline contract and each
  API endpoint. Run `pytest` and `ruff check .` before saying a milestone is done.
- Before any training run longer than ~10 minutes, state the command, config and expected time, and wait
  for confirmation. Support a `--limit N` flag for quick smoke tests.
- Every run writes `metrics.json`, the config used and the git commit hash to `reports/<run>/`.
- Report macro-F1 as the main metric. Do not report accuracy alone.
- Code must run on CPU for inference; use CUDA automatically when available.
- Keep functions small, typed (type hints) and documented with short docstrings.
- Windows + PowerShell is the main dev environment: use `pathlib`, no shell-specific paths.
