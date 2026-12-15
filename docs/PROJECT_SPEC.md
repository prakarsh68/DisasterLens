# DisasterLens — Implementation Spec for Claude Code

> **This is the primary working document.** `docs/DisasterLens Project Plan.pdf` is the human-facing plan;
> this file is the build spec. When they disagree, this file wins. Update the **Status** table as you go.

---

## 0. How to use this document

- Work **one milestone at a time** in order (M1 → M8). Each milestone lists goal, files, exact behaviour,
  tests and a **Done when** checklist. Do not start the next milestone until every box is ticked.
- At the end of each milestone: run `pytest` and `ruff check .`, update the Status table below, and suggest a
  git commit message (`Mx: <summary>`). The human commits and pushes.
- Follow `CLAUDE.md` working rules at all times (no hard-coded paths/labels, never reshuffle official splits,
  ask before long training runs, never commit data or weights).
- If something in the real data contradicts this spec, **stop and report it** instead of guessing.

### Status

| Milestone | Description | Status |
|---|---|---|
| M0 | Repo scaffold, env, .gitignore | ✅ done |
| M1a | `inspect_data.py`, `prepare.py`, config, tests | ✅ done (run on real data) |
| M1b | `lodo.py`, `dataset.py`, transforms, tests | ✅ done |
| M2 | Model 1 (informative) — trainer, evaluator, backbone comparison | 🟡 code + CPU/CUDA smoke done; awaiting GPU backbone comparison |
| M3 | Model 2A (humanitarian) + Model 2B (severity) + CLIP baseline | ⬜ |
| M4 | Inference pipeline, priority engine, Grad-CAM | ⬜ |
| M5 | FastAPI backend | ⬜ |
| M6 | Streamlit dashboard | ⬜ |
| M7 | Full evaluation suite (end-to-end, LODO, safety, errors) | ⬜ |
| M8 | Final docs, model card, reproduction guide | ⬜ |

---

## 1. Project summary

**Problem.** During disasters thousands of images are posted on social media. Most are irrelevant; the useful
ones (damage, injured people, rescue activity) are buried and responders cannot review them manually.

**Solution.** A two-stage image triage system built on pretrained models:
1. **Model 1 – Informative filter:** informative vs not informative.
2. **Model 2A – Humanitarian category** (informative images only): 4 merged classes.
3. **Model 2B – Damage severity** (informative images only): severe / mild / little-or-none.
4. **Priority engine:** 0–100 score + `needs_review` flag for low-confidence cases.
5. **Explainability:** Grad-CAM heatmaps for Model 2A and 2B.
6. **FastAPI backend + Streamlit dashboard** that ranks images for responders.

**USP.** Hierarchical design; leave-one-disaster-out (LODO) evaluation on unseen disasters; end-to-end error
accounting (Stage-1 errors propagated into Stage 2); built-in Grad-CAM; human-review queue; CLIP zero-shot
baseline vs fine-tuned backbones.

**SDGs.** 11.5 (reduce disaster losses) and 13 (climate action).

---

## 2. Data facts (from the real download — verified)

- Source: Hugging Face `QCRI/CrisisMMD` (CrisisMMD v2.0), at `data/raw/CrisisMMD/`.
- License: CC BY-NC-SA 4.0 (non-commercial research). Cite Alam et al., ICWSM 2018.
- 18,082 images on disk, 7 event folders under `data_image/`. 0 missing images in any split.
- Raw label files: `<task>/{train,dev,test}.json` with fields
  `event_name, tweet_id, image_id, tweet_text, image_path, image, label`.

Processed by `python -m disasterlens.data.prepare` into `data/processed/<task>.csv`
(columns: `image_id, image_path, label, label_id, raw_label, event_name, split`) and
`data/processed/label_maps/<task>.json`:

| Task | Model | Clean rows | train / dev / test | Classes |
|---|---|---|---|---|
| informative | 1 | 18,082 | 13,608 / 2,237 / 2,237 | informative, not_informative |
| humanitarian | 2A | 11,121 | 8,338 / 1,386 / 1,397 | affected_people, infrastructure_damage, not_humanitarian, rescue_volunteering_donation |
| damage | 2B | 3,526 | 2,468 / 529 / 529 | little_or_no_damage, mild_damage, severe_damage |

Notes:
- Humanitarian is filtered to images labelled *informative* and merged 8 → 4 classes (see `configs/data.yaml`).
- Damage is small: augmentation, class weighting and macro-F1 model selection matter most there.
- Read `reports/prepare_summary.md` for per-class counts before choosing loss weights.
- `image_path` in the CSVs is stored as `data/raw/CrisisMMD/data_image/...` (relative to repo root). On
  Kaggle/Colab the dataset root differs — see §4.3 (path remapping).

---

## 3. Target repository layout

```
disasterlens/
  CLAUDE.md  README.md  pyproject.toml  requirements.txt  .gitignore
  configs/
    data.yaml                    # exists
    train_base.yaml              # shared training defaults (M2)
    model1_informative.yaml      # M2
    model2a_humanitarian.yaml    # M3
    model2b_severity.yaml        # M3
    clip_baseline.yaml           # M3
    priority.yaml                # M4
    pipeline.yaml                # M4: which checkpoints the pipeline/API load
  docs/  (plan PDF, this spec)
  data/  (git-ignored: raw/, processed/, processed/lodo/)
  models/ (git-ignored: <task>/<run_name>/best.pt, label_map.json)
  reports/
    data_profile.md  prepare_summary.md        # exist
    runs/<run_name>/ metrics.json, config.yaml, history.csv, confusion_matrix.png, classification_report.txt
    backbone_comparison.csv  clip_vs_finetuned.csv  end_to_end.md  lodo.csv  safety.md  errors/
  src/disasterlens/
    data/  io.py inspect_data.py prepare.py  (exist)  lodo.py dataset.py transforms.py  (M1b)
    models/ factory.py train.py evaluate.py metrics.py clip_baseline.py
    pipeline/ predict.py priority.py gradcam.py
    api/ main.py schemas.py
    utils/ config.py seed.py device.py paths.py
  app/ streamlit_app.py
  scripts/ compare_backbones.py run_lodo.py run_all_eval.py kaggle_setup.md
  notebooks/ kaggle_train.ipynb   (thin wrapper that calls the package CLIs)
  tests/
```

---

## 4. Cross-cutting requirements

### 4.1 Dependencies
Add to `requirements.txt` as milestones need them (pin major versions):
`torch, torchvision` (install per https://pytorch.org for CUDA/CPU), `timm`, `scikit-learn`, `matplotlib`,
`open_clip_torch` (M3), `grad-cam` (M4), `fastapi`, `uvicorn[standard]`, `python-multipart`, `httpx` (M5),
`streamlit`, `requests` (M6). Python 3.11.

### 4.2 Utilities (`src/disasterlens/utils/`)
- `config.py`: `load_yaml(path)`, `merge(base, override)` (deep merge), CLI `--set key=value` overrides.
- `seed.py`: `set_seed(seed)` for random, numpy, torch (+ cudnn deterministic flag optional).
- `device.py`: `get_device(pref="auto")` → cuda if available else cpu (mps if present).
- `paths.py`: `remap_image_path(path, image_root)` — see 4.3. `run_name(task, backbone)` → `<task>_<backbone>_<YYYYmmdd-HHMM>`.

### 4.3 Image path remapping (needed for Kaggle/Colab)
CSV paths start with `data/raw/CrisisMMD/`. Add config key `image_root` (default `data/raw/CrisisMMD`) and a
CLI flag `--image-root`. `remap_image_path` replaces the leading `data/raw/CrisisMMD` with the given root.
Tests must cover Windows backslashes and an absolute Kaggle root such as `/kaggle/input/crisismmd/CrisisMMD`.

### 4.4 Windows compatibility
Main dev machine is Windows/PowerShell. Use `pathlib`; guard entry points with `if __name__ == "__main__":`;
DataLoader `num_workers` from config (default 2; 0 allowed); `persistent_workers` only when workers > 0.

### 4.5 Run outputs
Every training/eval run writes to `reports/runs/<run_name>/`: `config.yaml` (fully resolved), `metrics.json`,
`history.csv` (per-epoch loss/F1), `confusion_matrix.png`, `classification_report.txt`, `git_commit.txt`.
Checkpoints go to `models/<task>/<run_name>/best.pt` plus `label_map.json`.

Checkpoint dict format (used by pipeline/API):
```python
{"state_dict": ..., "backbone": "efficientnet_b0", "num_classes": 2,
 "label_map": {"labels": [...], "label_to_id": {...}}, "img_size": 224,
 "mean": [...], "std": [...], "config": {...}, "metrics": {"dev_macro_f1": ...}}
```

### 4.6 Testing rules
Unit tests must not need the real dataset or a GPU. Use tiny synthetic images (see `tests/test_prepare.py`),
`--limit`, and `pretrained=False` tiny models (e.g. `resnet18`) for trainer smoke tests.

---

## 5. Milestones

### M1b — LODO splits, Dataset, transforms

**Files:** `data/lodo.py`, `data/dataset.py`, `data/transforms.py`, `configs/data.yaml` (add `lodo` section), tests.

**`lodo.py`** — CLI `python -m disasterlens.data.lodo`
- For each task CSV and each held-out event E in `configs/data.yaml: lodo.holdout_events`:
  - train = rows with `event_name != E` and `split == "train"`
  - dev   = rows with `event_name != E` and `split == "dev"`
  - test  = **all** rows with `event_name == E` (any split)
- Write `data/processed/lodo/<task>/<E>.csv` with an added `lodo_split` column.
- Default holdout events (one per disaster type; confirm names against `data_profile.md`):
  `california_wildfires`, `mexico_earthquake`, `srilanka_floods`, `hurricane_maria`.
- Skip (with a warning) any task/event combination whose test set has < 50 rows or misses a class entirely;
  record skipped combos in `reports/lodo_manifest.md` together with per-split counts.

**`transforms.py`** — `build_transforms(img_size=224, train: bool, mean, std)`:
- train: `RandomResizedCrop(img_size, scale=(0.7, 1.0))`, `RandomHorizontalFlip()`,
  `ColorJitter(0.2, 0.2, 0.2, 0.05)`, `ToTensor`, `Normalize(mean, std)`. **No vertical flips.**
- eval: `Resize(int(img_size * 256 / 224))`, `CenterCrop(img_size)`, `ToTensor`, `Normalize`.
- mean/std come from the timm model's `pretrained_cfg` when available, else ImageNet defaults.

**`dataset.py`** — `CrisisImageDataset(csv_path, split, transform, image_root=None, limit=None, split_col="split")`
- Returns `(tensor, label_id)`; exposes `.labels`, `.class_counts()`, `.image_ids`.
- Open with PIL, `.convert("RGB")`; set `ImageFile.LOAD_TRUNCATED_IMAGES = True`.
- `limit` takes a stratified-ish first-N per class (deterministic) for smoke tests.
- Helper `make_loader(dataset, batch_size, train, num_workers)`; optional `WeightedRandomSampler` flag.
- Helper `class_weights(counts, cap=10.0)` → inverse-frequency weights normalised to mean 1, capped.

**Tests:** LODO never puts event E in train/dev; LODO test contains only E; transforms output shape
`(3, 224, 224)`; dataset length with/without limit; path remap; class weights sum/cap.

**Done when:** ☑ `python -m disasterlens.data.lodo` writes files + manifest ☑ tests pass ☑ ruff clean ☑ Status updated.

---

### M2 — Model 1 (informative filter): trainer, evaluator, backbone comparison

**Files:** `models/factory.py`, `models/metrics.py`, `models/train.py`, `models/evaluate.py`,
`configs/train_base.yaml`, `configs/model1_informative.yaml`, `scripts/compare_backbones.py`,
`scripts/kaggle_setup.md`, `notebooks/kaggle_train.ipynb`, tests.

**`factory.py`** — `create_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module`
via `timm.create_model(..., num_classes=...)`; `get_data_config(model)` → img_size/mean/std;
`freeze_backbone(model)` / `unfreeze_all(model)` (keep classifier trainable using `model.get_classifier()`).

**`configs/train_base.yaml`** (defaults; task configs override):
```yaml
seed: 42
image_root: data/raw/CrisisMMD
img_size: 224
batch_size: 32
num_workers: 2
amp: true
phase1: {epochs: 2, lr: 1.0e-3}                 # head only, backbone frozen
phase2: {epochs: 15, lr_backbone: 1.0e-4, lr_head: 1.0e-3, weight_decay: 0.05, warmup_epochs: 1}
scheduler: cosine
label_smoothing: 0.1
class_weighting: inverse_freq    # or: none
class_weight_cap: 10.0
weighted_sampler: false
early_stopping: {metric: dev_macro_f1, patience: 4}
grad_clip: 1.0
```

**`configs/model1_informative.yaml`:**
```yaml
task: informative
csv: data/processed/informative.csv
label_map: data/processed/label_maps/informative.json
backbones: [efficientnet_b0]   # decided 2026-12-15: one backbone for Model 1 (was: + resnet50, vit_small_patch16_224)
default_backbone: efficientnet_b0
selection: {metric: dev_macro_f1, constraint: {recall_class: informative, min_value: 0.90}}
```

**`train.py`** — CLI:
```
python -m disasterlens.models.train --config configs/model1_informative.yaml
       [--backbone resnet50] [--limit 200] [--epochs-override 1] [--image-root PATH]
       [--device auto|cpu|cuda] [--no-pretrained] [--set phase2.lr_backbone=5e-5]
```
Behaviour: load + merge configs; seed; build datasets (train/dev); compute class weights from train;
CrossEntropy with weights + label smoothing; AdamW with two param groups; cosine schedule with warmup;
AMP on CUDA only; gradient clipping; phase 1 (frozen) then phase 2 (unfrozen); evaluate dev each epoch;
keep best by dev macro-F1; early stopping; save checkpoint (format in §4.5) and all run outputs (§4.5);
print a final one-line summary. Progress via tqdm. Must also work on CPU with `--limit` for smoke tests.

**`metrics.py`** — `compute_metrics(y_true, y_pred, labels) -> dict` with accuracy, macro-F1, weighted-F1,
per-class precision/recall/F1/support, confusion matrix; `plot_confusion_matrix(cm, labels, path)` (normalised
+ counts); `classification_report_text(...)`.

**`evaluate.py`** — CLI:
`python -m disasterlens.models.evaluate --checkpoint models/informative/<run>/best.pt --split test [--csv ...] [--image-root ...]`
→ writes metrics to `reports/runs/<run>/eval_<split>/` and also saves `predictions.csv`
(`image_id, true, pred, confidence, prob_<class>...`) for later error analysis.

**`scripts/compare_backbones.py`** — trains every backbone listed in the task config (or `--backbones`),
evaluates on dev and test, writes/updates `reports/backbone_comparison.csv` with columns
`task, backbone, params_m, dev_macro_f1, test_macro_f1, test_acc, recall_<key_class>, ms_per_image_cpu, run_name`,
and prints the selected backbone according to `selection`.

**Kaggle workflow (`scripts/kaggle_setup.md` + `notebooks/kaggle_train.ipynb`):** GPU T4/P100, Internet on.
Steps: clone repo; `pip install -e .` + training deps; get data either by
`snapshot_download("QCRI/CrisisMMD", repo_type="dataset", local_dir="/kaggle/working/CrisisMMD")` or a
Kaggle Dataset upload; run `prepare` with `raw_root` overridden **or** copy `data/processed/` and use
`--image-root`; run training; zip `models/` + `reports/runs/` for download. The notebook only calls package
CLIs — no training logic inside the notebook.

**Before any full training run:** print the command, config, device and an estimated duration, then wait
for confirmation (CLAUDE.md rule). First do a smoke run: `--limit 200 --epochs-override 1`.

**Tests:** factory builds `resnet18` (pretrained=False) with right output dim; freeze/unfreeze toggles
`requires_grad`; metrics on a toy example; a CPU smoke train on ~24 synthetic images for 1 epoch writes
`best.pt`, `metrics.json`, `history.csv`; evaluate loads that checkpoint and writes `predictions.csv`.

**Done when:** ☑ smoke run works on CPU ☐ efficientnet_b0 trained (on GPU; single backbone by decision) ☐ `backbone_comparison.csv` filled
☐ chosen Model 1 checkpoint recorded in `configs/pipeline.yaml` ☑ tests + ruff ☐ Status updated.

---

### M3 — Model 2A, Model 2B, CLIP zero-shot baseline

**Configs:**
```yaml
# configs/model2a_humanitarian.yaml
task: humanitarian
csv: data/processed/humanitarian.csv
label_map: data/processed/label_maps/humanitarian.json
backbones: [convnext_tiny, vit_base_patch16_224, efficientnet_b2]
default_backbone: convnext_tiny
selection: {metric: dev_macro_f1}

# configs/model2b_severity.yaml
task: damage
csv: data/processed/damage.csv
label_map: data/processed/label_maps/damage.json
backbones: [resnet50, convnext_tiny, efficientnet_b2]
default_backbone: resnet50
selection: {metric: dev_macro_f1, tie_break: {recall_class: severe_damage}}
phase2: {epochs: 25}           # small dataset: more epochs, early stopping protects
weighted_sampler: true
```
Reuse the M2 trainer unchanged; only configs differ. If a change to the trainer is needed, make it generic.

**`clip_baseline.py`** — CLI `python -m disasterlens.models.clip_baseline --task humanitarian --split test`
- open_clip `ViT-B-32` (`laion2b_s34b_b79k`) by default; configurable in `configs/clip_baseline.yaml`.
- Prompt ensembles per class (several templates, averaged text embeddings), e.g. for damage:
  "a photo of severe damage after a disaster", "a photo of destroyed buildings", …;
  informative: "a photo showing a natural disaster or its aftermath" vs "a meme, advertisement or unrelated photo".
- Writes metrics with the same format as `evaluate.py` and appends to `reports/clip_vs_finetuned.csv`.

**Done when:** ☐ 2A and 2B backbone comparisons done ☐ best checkpoints recorded in `configs/pipeline.yaml`
☐ CLIP baseline for all 3 tasks ☐ `clip_vs_finetuned.csv` ☐ tests + ruff ☐ Status updated.

---

### M4 — Inference pipeline, priority engine, Grad-CAM

**`configs/pipeline.yaml`:**
```yaml
device: auto
model1: models/informative/<run>/best.pt
model2a: models/humanitarian/<run>/best.pt
model2b: models/damage/<run>/best.pt
informative_threshold: 0.5      # tune on dev for recall(informative) >= 0.90; store the tuned value here
gradcam: {enabled: true, targets: [model2a, model2b]}
priority_config: configs/priority.yaml
```

**`configs/priority.yaml`:**
```yaml
category_weight: {affected_people: 1.0, infrastructure_damage: 0.8,
                  rescue_volunteering_donation: 0.5, not_humanitarian: 0.1}
severity_weight: {severe_damage: 1.0, mild_damage: 0.6, little_or_no_damage: 0.2}
review: {min_p_informative: 0.60, min_conf_2a: 0.50, min_conf_2b: 0.50}
```

**`priority.py`** — pure functions (no torch):
```python
def priority_score(category, severity, p_informative, cfg) -> int:
    # round(100 * w_cat[category] * w_sev[severity] * p_informative), clipped to 0..100
def needs_review(p_informative, conf_2a, conf_2b, cfg) -> bool
```

**`predict.py`** — `class Predictor` loaded from `configs/pipeline.yaml`; models loaded once; eval mode;
`torch.inference_mode()`; each model uses its own img_size/mean/std from its checkpoint.
```python
Predictor.predict(image: PIL.Image | bytes | Path, image_id: str | None = None, with_gradcam: bool = True) -> dict
Predictor.predict_batch(images, with_gradcam=False) -> dict  # {"results": sorted by priority desc, "summary": {...}}
```
Output contract (must match exactly; validated by tests and the API schema):
```json
{
  "image_id": "str",
  "informative": {"label": "informative", "confidence": 0.93},
  "humanitarian": {"label": "infrastructure_damage", "confidence": 0.71, "probs": {"...": 0.0}},
  "severity": {"label": "severe_damage", "confidence": 0.66, "probs": {"...": 0.0}},
  "priority": 53,
  "needs_review": false,
  "gradcam": {"humanitarian": "<base64 PNG overlay>", "severity": "<base64 PNG overlay>"}
}
```
If not informative: `humanitarian`, `severity` and `gradcam` are `null` and `priority` is 0.
Batch `summary`: `total, informative, not_informative, by_category, by_severity, needs_review`.
CLI: `python -m disasterlens.pipeline.predict path/to/img_or_folder [--out results.json]`.

**`gradcam.py`** — using `pytorch-grad-cam`: `target_layer_for(model, backbone)`:
resnet → `layer4[-1]`; convnext → `stages[-1]`; efficientnet → `conv_head` (fallback `blocks[-1]`);
ViT → last block norm with a `reshape_transform` for the token grid. `overlay(image, cam) -> PIL.Image`;
`to_base64_png(img) -> str`. Heatmap for the predicted class.

**Tests:** priority/review edge cases (weights, rounding, clipping); predictor contract on tiny untrained
`resnet18` checkpoints created in a fixture; non-informative path returns nulls; batch sorted by priority;
Grad-CAM returns a valid base64 PNG of the input size.

**Done when:** ☐ CLI prints valid JSON for a folder of images ☐ threshold tuned on dev and stored ☐ tests + ruff ☐ Status updated.

---

### M5 — FastAPI backend

**Files:** `api/schemas.py` (pydantic models mirroring the contract), `api/main.py`, `tests/test_api.py`.

| Endpoint | Behaviour |
|---|---|
| `GET /health` | `{"status": "ok", "device": ..., "models": {"model1": run_name, ...}}` |
| `POST /predict` | multipart field `file` → single result (with Grad-CAM) |
| `POST /predict/batch` | multipart field `files` (≤ 50) → `{"results": [...], "summary": {...}}` sorted by priority; Grad-CAM off by default, `?gradcam=true` to enable |
| `GET /config/priority` | current priority weights and review thresholds |

- Predictor created once at startup (lifespan handler). Config path via env var `DISASTERLENS_PIPELINE`
  (default `configs/pipeline.yaml`).
- Reject non-images (415) and files > 10 MB (413); clear JSON error messages.
- CORS enabled for `http://localhost:8501` (Streamlit).
- Run: `uvicorn disasterlens.api.main:app --reload --port 8000`.
- Tests use FastAPI `TestClient` with a fixture pipeline of tiny untrained models.

**Done when:** ☐ all endpoints work locally on CPU ☐ `tests/test_api.py` passes ☐ README has run command ☐ Status updated.

---

### M6 — Streamlit dashboard (`app/streamlit_app.py`)

Talks to the API over HTTP (`API_URL` env var, default `http://localhost:8000`). Run:
`streamlit run app/streamlit_app.py`.

Pages / sections:
1. **Upload** — drag-and-drop one or many images → calls `/predict/batch`.
2. **Summary bar** — e.g. "120 uploaded → 45 informative → 12 severe", category and severity counts (simple bar charts).
3. **Triage board** — cards sorted by priority: thumbnail, priority badge, severity colour tag
   (red = severe, orange = mild, green = little/none), category, confidences; non-informative images collapsed
   in a separate expander.
4. **Detail view** — selected image large, class probabilities as bars, Grad-CAM toggle (calls `/predict` for
   the heatmap on demand).
5. **Review queue** — `needs_review == true` items.
6. **Filters** (sidebar) — category, severity, min priority, show/hide non-informative.
7. **Privacy option** — "Blur faces" checkbox (OpenCV Haar cascade, applied client-side before display).
8. **Export** — download results as CSV.

Handle API-down state gracefully (clear message + how to start the API). Cache thumbnails.

**Done when:** ☐ end-to-end demo works with the trained models ☐ screenshots saved to `docs/screenshots/` ☐ Status updated.

---

### M7 — Evaluation suite

**`scripts/run_all_eval.py`** — one command that regenerates every report (no hand-made numbers):

| Report | Content |
|---|---|
| `reports/backbone_comparison.csv` | from M2/M3 (re-read, not retrained) |
| `reports/clip_vs_finetuned.csv` | macro-F1 per task: CLIP vs selected fine-tuned |
| `reports/end_to_end.md` | Stage-2 metrics on the **test images Model 1 predicts informative** (vs on ground-truth informative); count of informative images lost by Model 1, by humanitarian class |
| `reports/lodo.csv` + `reports/lodo.md` | `scripts/run_lodo.py`: for each holdout event and task, train selected backbone on LODO split (same config) and report macro-F1 vs official-split macro-F1 and the drop. **GPU-heavy: confirm with the human before running; allow `--tasks`, `--events`.** |
| `reports/safety.md` | recall of `severe_damage` and `affected_people`; how many severe/affected test images end up in `needs_review` vs confidently mis-ranked |
| `reports/errors/<task>/` | top-20 most confident mistakes per model: image + Grad-CAM overlay + true/pred, plus an `index.md` |
| `reports/latency.md` | ms/image for full pipeline on CPU (and GPU if available), batch of 32 |

**Done when:** ☐ `python scripts/run_all_eval.py --skip-lodo` reproduces all non-LODO reports
☐ LODO run completed (on GPU) ☐ Status updated.

---

### M8 — Final package

- `README.md`: overview, architecture diagram (text), setup, data download, full reproduction commands
  (prepare → train → evaluate → API → dashboard), results table (pulled from reports), screenshots.
- `docs/MODEL_CARD.md`: intended use (decision support, not autonomous), data, metrics, LODO generalisation,
  limitations (2017 events, crowd-sourced label noise, regional bias), ethics (injured people, face blurring,
  non-commercial license).
- `docs/RESULTS.md`: all key tables and plots for the report/presentation.
- Clean repo: no notebooks with outputs > 1 MB, no secrets, `pytest` + `ruff` green.

**Done when:** ☐ a fresh clone can follow README end to end ☐ Status updated (all ✅).

---

## 6. Metrics and definitions

- **Primary metric:** macro-F1 (classes are imbalanced). Always report per-class precision/recall too.
- **Model 1 operating point:** threshold on p(informative) chosen on dev so recall(informative) ≥ 0.90.
- **Safety metrics:** recall(severe_damage), recall(affected_people).
- **End-to-end:** Stage-2 metrics computed on Model 1's predicted-informative set, not on ground truth.
- **LODO drop:** official-split macro-F1 − LODO macro-F1 (per task, per held-out event).
- **Priority:** `round(100 × w_cat × w_sev × p_informative)`; weights in `configs/priority.yaml`.

---

## 7. Ready-to-paste prompts (one per milestone)

**M1b**
> Read CLAUDE.md and docs/PROJECT_SPEC.md (§2, §4, §5 M1b). Check reports/data_profile.md for the exact
> event names. Implement lodo.py, transforms.py, dataset.py and the utils from §4.2–4.4 with tests. Run the
> LODO script, pytest and ruff, update the Status table, and propose a commit message.

**M2**
> Implement M2 from docs/PROJECT_SPEC.md (factory, metrics, train, evaluate, compare_backbones, Kaggle setup +
> notebook) with tests. Add training deps to requirements.txt. Do a CPU smoke run with --limit 200
> --epochs-override 1. Do NOT start full training: give me the exact commands for Kaggle and wait.

**M3**
> Implement M3 from docs/PROJECT_SPEC.md: configs for Model 2A/2B and clip_baseline.py with tests. Run CLIP
> baselines if feasible on this machine (ask first if slow). Give me the Kaggle commands for the 2A/2B
> backbone comparisons and wait. After I put the checkpoints in models/, fill configs/pipeline.yaml.

**M4**
> Implement M4 from docs/PROJECT_SPEC.md (priority, predictor, Grad-CAM, CLI) using the checkpoints in
> configs/pipeline.yaml. Tune the informative threshold on dev and store it. Tests + ruff, update Status.

**M5**
> Implement M5 (FastAPI) from docs/PROJECT_SPEC.md with tests using a tiny fixture pipeline. Start the API
> locally and show me a /predict response for one test image.

**M6**
> Implement M6 (Streamlit dashboard) from docs/PROJECT_SPEC.md. Tell me how to run API + dashboard together.
> Save screenshots to docs/screenshots/.

**M7**
> Implement M7 from docs/PROJECT_SPEC.md. Run run_all_eval.py --skip-lodo locally. Prepare the LODO
> commands for Kaggle and wait for my confirmation before any LODO training.

**M8**
> Implement M8 from docs/PROJECT_SPEC.md: README, MODEL_CARD, RESULTS from the generated reports.
> Verify a clean-clone reproduction path and mark every milestone done.
