# CLAUDE.md — DisasterLens

Two-stage disaster image triage (SDG 11.5 / 13). Model 1 = informative filter, Model 2A = humanitarian
category (4 merged classes), Model 2B = damage severity, then priority score + Grad-CAM + FastAPI + Streamlit.

## Source of truth
1. **`docs/PROJECT_SPEC.md`** — build spec: data facts, file layout, interfaces, milestones M1b–M8,
   acceptance criteria and the Status table. Read it at the start of every session.
2. `docs/DisasterLens Project Plan.pdf` — human-facing plan (context only; the spec wins if they differ).
3. `reports/data_profile.md`, `reports/prepare_summary.md` — real data facts.

Dataset: CrisisMMD v2.0 from Hugging Face (`QCRI/CrisisMMD`) at `data/raw/CrisisMMD/` (18,082 images).
Processed CSVs: `data/processed/{informative,humanitarian,damage}.csv` (M1a done).

## Working rules
- Work milestone by milestone as listed in the spec. Finish, test and update the Status table before moving on.
- Before changing data code, read `reports/data_profile.md`. Never assume label strings; unknown labels raise.
- Everything configurable lives in `configs/*.yaml`. No hard-coded paths, labels or hyperparameters.
- One generic trainer (`models/train.py`) drives all three models via config.
- Never reshuffle the official CrisisMMD train/dev/test split. LODO splits are separate files.
- Never commit `data/`, `models/`, `outputs/` or weights (`*.pt` etc.). Keep `.gitignore` up to date.
- Write pytest tests for data transforms, the priority function, the pipeline contract and every API
  endpoint. Tests must run without the real dataset or a GPU. Run `pytest` and `ruff check .` before
  saying a milestone is done.
- Before any training run longer than ~10 minutes, state the command, config, device and expected time,
  and wait for confirmation. Always smoke-test first with `--limit` and one epoch.
- Every run writes resolved config, metrics.json, history and git commit hash to `reports/runs/<run_name>/`.
- Report macro-F1 as the main metric; never accuracy alone.
- Inference must work on CPU; use CUDA automatically when available.
- Small, typed, documented functions. Windows + PowerShell is the main dev environment: use `pathlib`,
  guard entry points with `if __name__ == "__main__":`.
- If the real data or environment contradicts the spec, stop and report instead of guessing.
- At the end of each milestone, propose a commit message `Mx: <summary>`; the human commits and pushes.
