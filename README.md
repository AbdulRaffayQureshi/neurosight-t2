<div align="center">

# NeuroSight-T2

**Explainable 2.5D Axial T2-FLAIR MRI staging of Alzheimer's disease: CN vs. MCI vs. AD.**
Subject-level leakage-proof training, live Grad-CAM, and a hot-swappable FastAPI + Next.js inference stack.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14.2-000000?logo=nextdotjs&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose_v2-2496ED?logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/pytest-126_passing-0A9EDC?logo=pytest&logoColor=white)
![ADNI](https://img.shields.io/badge/data-ADNI_Research_Use-6f42c1)

</div>

---

## UI Showcase

![Live scan analysis](./docs/images/live-scan-analysis.png)
*Live Scan Analysis: NIfTI/PNG/JPG upload, axial slice selector, Grad-CAM overlay / side-by-side / heatmap-only views, class probabilities, and CPU inference latency.*

![Model evaluation](./docs/images/model-evaluation.png)
*Model Evaluation: patient-level KPIs, 3×3 confusion matrix, per-class precision/recall/F1, and the four-model ablation table with chart.*

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Repository Layout](#2-repository-layout)
3. [Engineering Journey and Vanilla Linux Data Pipeline](#3-engineering-journey-and-vanilla-linux-data-pipeline)
4. [Quota-Safe Kaggle GPU T4 Training Workflow](#4-quota-safe-kaggle-gpu-t4-training-workflow)
5. [Patient-Level Evaluation and Model Selection](#5-patient-level-evaluation-and-model-selection)
6. [Prerequisites and Quickstart](#6-prerequisites-and-quickstart)
7. [REST API Contract](#7-rest-api-contract)
8. [Data Governance, ADNI Acknowledgment and Clinical Disclaimer](#8-data-governance-adni-acknowledgment-and-clinical-disclaimer)

---

## 1. System Architecture

### 1a. End-to-End Lifecycle

```mermaid
flowchart LR
    A["Vanilla Linux / WSL2 data prep<br/>(unzip, dcm2niix, find, zip)"] --> B["Private Kaggle Dataset<br/>adni_t2_flair_kaggle.zip"]
    B --> C["GPU T4 training commit<br/>(Save and Run All)"]
    C --> D["neurosight_artifacts.zip"]
    D --> E["Local backend/artifacts/<br/>(read-only bind mount)"]
    E --> F["FastAPI + Next.js dashboard<br/>(docker compose up)"]
```

### 1b. Request and Code Interconnection

`shared/` is the single source of truth for preprocessing, model construction, checkpoint loading, and Grad-CAM. Both `ml/` (training & evaluation) and `backend/` (serving) import it directly so train-time and serve-time tensors stay identical by construction.

```mermaid
flowchart TB
    subgraph shared["shared/ (single source of truth)"]
        P["preprocessing.py<br/>PreprocessConfig + preprocess()"]
        G["gradcam_utils.py<br/>build_resnet_model, load_checkpoint,<br/>load_ensemble, GradCamEngine,<br/>EnsembleGradCamEngine"]
    end

    subgraph ml["ml/ (training and eval, Kaggle GPU T4)"]
        MF["metadata_filter.py"] --> DS["dataset_split.py<br/>(LeakageError guard)"]
        DS --> DT["dataset.py"] --> TR["train_resnet.py"]
        TR --> EE["eval_ensemble.py<br/>(zero-retrain soft vote)"]
    end

    subgraph be["backend/ (FastAPI)"]
        INF["inference.py<br/>InferenceService"] --> API["main.py<br/>POST /api/predict"]
    end

    FE["frontend/ (Next.js 14)<br/>UploadZone, GradCamViewer,<br/>ProbabilityChart, MetricsTab"]

    P --> DT
    P --> INF
    G --> TR
    G --> EE
    G --> INF
    EE -- "neurosight_artifacts.zip" --> ART["backend/artifacts/"]
    ART --> INF
    FE -- "multipart upload" --> API
    API -- "probabilities + base64 PNGs" --> FE

    subgraph lock["Thread-safe inference"]
        L1["preprocess() runs outside the lock"] --> L2["threading.Lock:<br/>predict_probabilities + Grad-CAM"]
    end
    INF --> lock
    L2 --> H1["ResNet-18/50: hook layer4[-1]"]
    L2 --> H2["DenseNet-121: hook out-of-place features[-1]"]
```

Notes:
- `/api/predict` executes preprocessing lock-free, then serializes forward passes and Grad-CAM backward hooks under one `threading.Lock` because hook state is per-model.
- DenseNet-121 patches its forward pass to use an out-of-place final ReLU so Grad-CAM hooks on `features[-1]` (`norm5`) never corrupt hooked activations.
- `backend/` never re-implements preprocessing or classifier heads.

---

## 2. Repository Layout

```text
neurosight-t2/
├── .env.example                 # DATA_DIR, MODEL_WEIGHTS_PATH, PREPROCESS_CONFIG_PATH, METRICS_JSON_PATH, API_HOST, API_PORT, CORS_ORIGINS
├── docker-compose.yml           # backend + frontend, backend/artifacts bind-mounted :ro
├── pyproject.toml               # single uv project, Python 3.11, CPU-only torch index
├── shared/
│   ├── preprocessing.py         # PreprocessConfig + preprocess(): NIfTI/PNG/JPG -> 3-channel 224x224 tensor
│   └── gradcam_utils.py         # model factory, checkpoint & manifest IO, soft voting, GradCamEngine & EnsembleGradCamEngine
├── ml/
│   ├── metadata_filter.py       # ADNI metadata -> manifest.csv, LABEL_TO_ID = {CN:0, MCI:1, AD:2}
│   ├── dataset_split.py         # subject-level 70/15/15 split, seed 42, hard LeakageError
│   ├── dataset.py               # torch Dataset using shared preprocessing
│   ├── train_resnet.py          # warmup + fine-tune loop for resnet18/resnet50/densenet121, early stopping, patient-level metrics
│   └── eval_ensemble.py         # leakage-checked soft-voting ensemble evaluator, writes ensemble_manifest.json + test_metrics.json
├── backend/
│   ├── config.py                # get_settings(): all paths/ports/CORS from .env
│   ├── schemas.py               # strict Pydantic v2 response models (single + optional ensemble extensions)
│   ├── inference.py             # InferenceService (single .pt or ensemble .json loader, thread lock, Grad-CAM)
│   ├── main.py                  # create_app(); /health, /api/predict, /api/metrics
│   ├── Dockerfile
│   └── artifacts/               # drop trained artifacts here (weights gitignored)
├── frontend/                    # Next.js 14 App Router, strict TS, Tailwind dark theme, Recharts
├── notebooks/
│   └── kaggle_runner.ipynb      # one-shot Kaggle GPU T4 training + ensemble orchestrator
├── tests/                       # 126 pytest tests (env, split, preprocessing, DenseNet/ensemble, training smoke, API)
├── docs/images/                 # README screenshots
└── data/                        # gitignored (raw/, processed/)
```

---

## 3. Engineering Journey and Vanilla Linux Data Pipeline

### 3.1 From LONI Downloads to 741 Harmonized Volumes

1. **Access.** Official ADNI LONI IDA approval, followed by Advanced Search for Axial T2-FLAIR scans downloaded via collection carts as multiple ZIP archives.
2. **Cohort.** After sequence/orientation filtering and harmonization, the dataset contains **741 Axial T2-FLAIR `.nii` volumes**: **CN 163**, **MCI/EMCI/LMCI 476**, **AD 102** (early and late MCI consolidated into MCI).
3. **Verification.** Each archive was unpacked, converted, and counted before merging into the final collection.
4. **Packaging.** The harmonized `ADNI/` folder and `adni_t2_metadata.csv` were bundled into `adni_t2_flair_kaggle.zip` and uploaded as a private Kaggle Dataset.

### 3.2 Vanilla Linux / WSL2 Data Engineering

All data unpacking, DICOM-to-NIfTI conversion, integrity checks, and Kaggle bundling were performed using standard Linux CLI tools on WSL2 Ubuntu:

```bash
# 0. Tooling
sudo apt-get update && sudo apt-get install -y unzip dcm2niix pigz

# 1. Extract every top-level ADNI download ZIP into its own directory
mkdir -p data/raw/ADNI_dcm
for z in ~/adni_zips/ADNI_*.zip; do
  d="data/raw/ADNI_dcm/$(basename "${z%.zip}")"
  mkdir -p "$d" && unzip -q -o "$z" -d "$d"
done

# 2. Extract nested archives repeatedly until none remain
while [ -n "$(find data/raw/ADNI_dcm -type f \( -name '*.zip' -o -name '*.tar.gz' \) -print -quit)" ]; do
  find data/raw/ADNI_dcm -type f -name '*.zip' -print0 | while IFS= read -r -d '' z; do
    unzip -q -o "$z" -d "${z%.zip}" && rm -f "$z"
  done
  find data/raw/ADNI_dcm -type f -name '*.tar.gz' -print0 | while IFS= read -r -d '' t; do
    mkdir -p "${t%.tar.gz}" && tar -xzf "$t" -C "${t%.tar.gz}" && rm -f "$t"
  done
done

# 3. DICOM -> NIfTI harmonization: one .nii per series, deterministic names
mkdir -p staging/ADNI
find data/raw/ADNI_dcm -type f -name '*.dcm' -printf '%h\n' | sort -u | while IFS= read -r series_dir; do
  dcm2niix -z n -f "%i_%s" -o staging/ADNI "$series_dir" >/dev/null
done

# 4. Verify counts and catch empty/corrupt outputs
echo "NIfTI volumes: $(find staging/ADNI -name '*.nii' | wc -l)"    # expect 741 harmonized scans
find staging/ADNI -name '*.nii' -size -100k -print                 # flag suspiciously small files

# 5. Package ADNI/ + adni_t2_metadata.csv for private Kaggle Dataset upload
cp path/to/adni_t2_metadata.csv staging/
(cd staging && zip -qr -9 ../adni_t2_flair_kaggle.zip ADNI adni_t2_metadata.csv)
unzip -l adni_t2_flair_kaggle.zip | tail -n 1
```

### 3.3 Zero Patient Leakage

Subjects frequently have multiple longitudinal scans (741 scans across fewer unique subjects). A scan-level random split would leak the same patient's anatomy across train and test. NeuroSight-T2 prevents leakage structurally:

| Guard | Mechanism |
| :--- | :--- |
| Grouping key | `subject_id` (PTID), never `image_id` |
| Pipeline | `ml/metadata_filter.py` (labels, `manifest.csv`) → `ml/dataset_split.py` (stratified subject-level split) |
| Ratios and seed | 70 / 15 / 15, seed `42` |
| Enforcement | Hard `LeakageError` on any `subject_id` or `image_id` overlap across train/val/test (re-checked inside `ml/eval_ensemble.py`) |
| Audit trail | `split_summary.json` written beside `train.csv`, `val.csv`, `test.csv` |
| Evaluation level | Headline metrics reported per subject (**94 test subjects / 103 test scans**), with scan-level metrics preserved in `test_metrics.json` |

Training choices:
- **Input:** 2.5D axial stacking of three consecutive slices `[z-1, z, z+1]` as 3 channels, enabling ImageNet-pretrained 2D backbones without 3D overfitting.
- **Preprocessing:** `[1, 99]` percentile intensity clipping, resize to 224×224, ImageNet mean/std normalization, all inside `shared/preprocessing.py`.
- **Loss:** class-weighted `CrossEntropyLoss` with `label_smoothing=0.05` to counter the 476 / 163 / 102 imbalance.
- **Schedule:** 2 frozen-backbone warmup epochs (head only, pretrained BatchNorm stats frozen), followed by cosine annealing from `1e-4` with early stopping (`patience=8`) on validation Macro F1, seed `42`.

---

## 4. Quota-Safe Kaggle GPU T4 Training Workflow

To preserve weekly Kaggle GPU quota, training runs as a **single background commit** rather than idle interactive sessions.

`notebooks/kaggle_runner.ipynb`:
1. Reads `GITHUB_TOKEN` from Kaggle Secrets and clones this repository so training always uses the committed `ml/` and `shared/` modules.
2. Mounts the private Kaggle Dataset read-only under `/kaggle/input/...` (raw ADNI data never touches GitHub).
3. Runs `ml.metadata_filter` and `ml.dataset_split` (`LeakageError` guard active).
4. Trains **ResNet-18** (`--no_legacy_alias`), then **DenseNet-121** (`--no_legacy_alias`), then **ResNet-50** last (so the default alias `resnet_t2_best.pt`, `preprocessing_config.json`, and top-level `test_metrics.json` keys all describe the primary ResNet-50 model), and finishes with `ml.eval_ensemble` (zero retraining) on the exact same `test.csv`.
5. Verifies all 4 model entries and all 10 expected files under `/kaggle/working/artifacts/`, then bundles them into `/kaggle/working/neurosight_artifacts.zip`.

Executed via **Save Version → Save & Run All (Commit)** on **GPU T4 x2**, the entire 3-backbone training + ensemble evaluation pipeline completed in **9m 1s**.

### Artifacts in `neurosight_artifacts.zip` (10)

| # | File | Purpose |
| :-: | :--- | :--- |
| 1 | `resnet18_t2_best.pt` | ResNet-18 best-validation checkpoint |
| 2 | `resnet50_t2_best.pt` | ResNet-50 best-validation checkpoint (best epoch 7) |
| 3 | `densenet121_t2_best.pt` | DenseNet-121 best-validation checkpoint |
| 4 | `resnet_t2_best.pt` | Production default alias (copy of `resnet50_t2_best.pt`) |
| 5 | `preprocessing_config.json` | Production default preprocessing config (`resnet50`) |
| 6 | `preprocessing_config.resnet18.json` | ResNet-18 preprocessing config |
| 7 | `preprocessing_config.resnet50.json` | ResNet-50 preprocessing config |
| 8 | `preprocessing_config.densenet121.json` | DenseNet-121 preprocessing config |
| 9 | `ensemble_manifest.json` | Soft-vote (`soft_vote_mean`) member manifest for `resnet50` + `densenet121` |
| 10 | `test_metrics.json` | Four-model patient/scan-level metrics, per-class scores, confusion matrices, and ablation rows |

### Hot-Swap Without Rebuilding Images

`docker-compose.yml` bind-mounts `./backend/artifacts` into `/app/backend/artifacts` **read-only (`:ro`)**. Containers hold code; artifacts live on disk.

```bash
unzip -o neurosight_artifacts.zip -d backend/artifacts/
docker compose restart backend      # picks up new weights with no image rebuild
```

---

## 5. Patient-Level Evaluation and Model Selection

**Held-out test set: 94 ADNI subjects / 103 scans** (subject support: CN 24, MCI 56, AD 14). Zero test subjects appear in training or validation.

| Model | Macro F1 | Balanced Acc | Macro ROC-AUC | F1 CN | F1 MCI | F1 AD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 0.395 | 0.401 | 0.566 | 0.222 | 0.677 | 0.286 |
| **ResNet-50 (production default, best epoch 7 / 15)** | **0.494** | **0.486** | **0.697** | **0.296** | 0.648 | **0.538** |
| DenseNet-121 | 0.418 | 0.421 | 0.565 | 0.270 | 0.699 | 0.286 |
| Soft-Voting Ensemble (ResNet-50 + DenseNet-121) | 0.427 | 0.415 | 0.673 | 0.217 | **0.700** | 0.364 |

ResNet-50 patient-level confusion matrix (rows = true CN/MCI/AD, columns = predicted):

```text
         CN  MCI  AD
CN        8   14   2
MCI      18   35   3
AD        4    3   7
```

ResNet-50 patient-level per-class ROC-AUC: CN `0.566`, MCI `0.686`, AD `0.838`.

### Why ResNet-50 Ships Instead of the 50/50 Ensemble

- **Higher on every aggregate metric:** Macro F1 `0.494` vs. `0.427`, Balanced Accuracy `0.486` vs. `0.415`, Macro ROC-AUC `0.697` vs. `0.673`.
- **Stronger minority-class separation:** AD F1 `0.538` vs. `0.364` and CN F1 `0.296` vs. `0.217`. The ensemble only edges ahead on the majority class (MCI `0.700` vs. `0.648`).
- **Why equal-weight averaging lost:** An unweighted 50/50 soft vote lets the weaker DenseNet-121 (`0.565` Macro ROC-AUC, `0.286` AD F1) dilute ResNet-50's stronger AD signal.
- **Lower CPU latency:** ~`1.26 s` per request for ResNet-50 vs. ~`2×` latency for two-model ensemble inference + dual Grad-CAM.
- **Operational simplicity:** One checkpoint, one hook target, one preprocessing config—while ensemble serving remains one env-var swap away (`MODEL_WEIGHTS_PATH=/app/backend/artifacts/ensemble_manifest.json`, see [§6.4](#64-hot-swapping-models)).

### Honest Limitations

- **Modest absolute performance:** Macro F1 ≈ `0.49` clears the `0.33` chance baseline but is far below clinical readiness. CN↔MCI overlap is the primary failure mode (**32 of 94** test subjects cross between CN and MCI: `14` CN→MCI and `18` MCI→CN, with **21 of 56** true MCI subjects misclassified overall).
- **Small test cohort:** AD support is **n = 14** subjects, so a single subject flips AD F1 by several points; inter-model gaps carry meaningful sampling variance.
- **Validation-to-test variance:** ResNet-50 scored `0.402` best-epoch validation Macro F1 vs. `0.494` test Macro F1—typical noise on small cohorts rather than a generalization guarantee.
- **Scope:** Single T2-FLAIR modality, 2.5D slice stack, single seed (`42`), single split, and no external validation cohort.

---

## 6. Prerequisites and Quickstart

### 6.1 Prerequisites

| Use case | Requirement |
| :--- | :--- |
| Docker path (recommended) | Git; Docker Desktop or Docker Engine **with Compose v2** |
| Local backend development | [`uv`](https://docs.astral.sh/uv/), Python **3.11** (`>=3.11,<3.12`) |
| Local frontend development | Node.js **20+** and npm |
| Training | Kaggle account with GPU T4 quota and a private dataset containing `adni_t2_flair_kaggle.zip` |

Local PyTorch uses the **CPU-only** wheel index (`pytorch-cpu` in `pyproject.toml`).

### 6.2 Single-Command Launch

```bash
git clone [https://github.com/AbdulRaffayQureshi/neurosight-t2.git](https://github.com/AbdulRaffayQureshi/neurosight-t2.git)
cd neurosight-t2

# Unpack trained artifacts (from neurosight_artifacts.zip) into backend/artifacts/
unzip -o /path/to/neurosight_artifacts.zip -d backend/artifacts/

docker compose up --build -d
```

Verify:

```bash
curl -fsS http://localhost:8000/health && echo ""   # {"status":"ok","model_loaded":true,"backbone":"resnet50","device":"cpu"}
docker compose ps                                   # backend should report "healthy"
# Open http://localhost:3000 in your browser
```

The frontend waits for `backend` to report healthy (`depends_on: condition: service_healthy`).

**Degraded mode (before weights are placed).** If `MODEL_WEIGHTS_PATH` does not exist, the stack still starts: `/health` returns `200` with `model_loaded: false`, `/api/predict` returns `503`, and the UI displays a non-blocking amber status pill. Drop the artifacts in and run `docker compose restart backend`. A *present but invalid* checkpoint or backbone mismatch intentionally aborts startup (fail-fast).

`NEXT_PUBLIC_API_URL` is baked into the client bundle at build time (`args` in `docker-compose.yml`). Change it and rebuild `frontend` if hosting the API elsewhere.

### 6.3 Ports and Environment

| Variable | Compose value |
| :--- | :--- |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` |
| `CORS_ORIGINS` | `http://localhost:3000` |
| `DATA_DIR` | `/app/data` |
| `MODEL_WEIGHTS_PATH` | `/app/backend/artifacts/resnet_t2_best.pt` |
| `PREPROCESS_CONFIG_PATH` | `/app/backend/artifacts/preprocessing_config.json` |
| `METRICS_JSON_PATH` | `/app/backend/artifacts/test_metrics.json` |

### 6.4 Hot-Swapping Models

Update `MODEL_WEIGHTS_PATH` (and `PREPROCESS_CONFIG_PATH` for single non-primary backbones) under `backend.environment` in `docker-compose.yml`, then recreate only the backend container—no rebuild required:

```yaml
# ResNet-50 (production default)
MODEL_WEIGHTS_PATH: /app/backend/artifacts/resnet_t2_best.pt
PREPROCESS_CONFIG_PATH: /app/backend/artifacts/preprocessing_config.json

# DenseNet-121
MODEL_WEIGHTS_PATH: /app/backend/artifacts/densenet121_t2_best.pt
PREPROCESS_CONFIG_PATH: /app/backend/artifacts/preprocessing_config.densenet121.json

# ResNet-18
MODEL_WEIGHTS_PATH: /app/backend/artifacts/resnet18_t2_best.pt
PREPROCESS_CONFIG_PATH: /app/backend/artifacts/preprocessing_config.resnet18.json

# Soft-voting ensemble (ResNet-50 + DenseNet-121) — selected automatically when path ends in .json
MODEL_WEIGHTS_PATH: /app/backend/artifacts/ensemble_manifest.json
PREPROCESS_CONFIG_PATH: /app/backend/artifacts/preprocessing_config.json
```

```bash
docker compose up -d --force-recreate backend
curl -fsS http://localhost:8000/health && echo ""
```

Single-model serving enforces that the checkpoint's `model_backbone` matches `preprocessing_config.<backbone>.json`; ensemble serving enforces that `model_backbone` belongs to the manifest's `members`.

### 6.5 Local Development and Verification

```bash
# Backend
cp .env.example .env
uv sync
uv run pytest -v                                   # 126 passing
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Frontend
cd frontend
cp .env.local.example .env.local                   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm ci
npx tsc --noEmit
npm run build
npm run dev                                        # http://localhost:3000
```

---

## 7. REST API Contract

| Method | Endpoint | Purpose | Success | Errors |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | Liveness, `model_loaded`, active `backbone` (or ensemble name), `device` | `200` (also when degraded) | none |
| `POST` | `/api/predict` | Multipart scan upload → class probabilities + Grad-CAM base64 PNGs | `200` | see below |
| `GET` | `/api/metrics` | Raw `test_metrics.json` (`application/json`) | `200` | `404` if absent |

**Supported uploads:** `.nii`, `.nii.gz`, `.png`, `.jpg`, `.jpeg` (max **100 MB**). Optional axial `slice_index` applies to volumetric scans (default: middle slice, `slice_ratio = 0.50`).

**Locked error map** (JSON body `{"detail": "<message>"}`):

| Code | Cause |
| :-: | :--- |
| `400` | Invalid `slice_index` |
| `413` | Upload exceeds 100 MB |
| `415` | Unsupported file format |
| `422` | Corrupt image or empty upload |
| `503` | Model not loaded (degraded mode) |
| `500` | Configuration, checkpoint, or internal error |

**Response behavior:**
- Probabilities are ordered `{CN, MCI, AD}`. Image fields (`original_slice_b64`, `heatmap_only_b64`, `gradcam_overlay_b64`) are raw base64 PNG strings with no `data:` prefix.
- **Single-backbone mode:** Returns the exact 10 core keys (`predicted_class`, `confidence`, `probabilities`, `slice_index_used`, `total_slices`, `original_slice_b64`, `heatmap_only_b64`, `gradcam_overlay_b64`, `inference_ms`, `model_version`); ensemble-only fields are omitted on the wire.
- **Ensemble mode (`MODEL_WEIGHTS_PATH` ending in `.json`):** Keeps all 10 core keys intact for full frontend compatibility (`probabilities` = soft-vote mean, `heatmap_only_b64` / `gradcam_overlay_b64` = min-max-renormalized mean of member Grad-CAMs) and appends 4 optional metadata keys: `serving_mode` (`"ensemble"`), `ensemble_members`, `member_probabilities` (per-member softmax), and `heatmap_source` (`"member_mean"`).

---

## 8. Data Governance, ADNI Acknowledgment and Clinical Disclaimer

**Research and educational use only.** NeuroSight-T2 is a research prototype. It is **not** an FDA-cleared or CE-marked medical device, is **not** a diagnostic tool, and must not inform clinical decisions. Reported metrics come from a small single-cohort held-out set and are not evidence of clinical performance.

**Data governance.** In strict compliance with the ADNI Data Use Agreement, this repository contains **no** raw ADNI scans (`.nii`, `.nii.gz`, `.dcm`), **no** participant-level metadata (`*.csv`, manifests, split files), and **no** trained weights (`*.pt`). These paths are gitignored. To reproduce training, apply for ADNI access at [adni.loni.usc.edu](https://adni.loni.usc.edu) and run the pipeline in [§3](#3-engineering-journey-and-vanilla-linux-data-pipeline).

**ADNI acknowledgment.** Data used in the preparation of this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database ([adni.loni.usc.edu](https://adni.loni.usc.edu)). The ADNI investigators contributed to the design and implementation of ADNI and/or provided data but did not participate in the analysis or writing of this work. A complete listing of ADNI investigators can be found at: <http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf>. Data collection and sharing for ADNI was funded by the National Institutes of Health (U01 AG024904) and DOD ADNI (Department of Defense award number W81XWH-12-2-0012).

---

<div align="center">

Built by [Abdul Raffay](https://github.com/AbdulRaffayQureshi) · Python 3.11 · PyTorch · FastAPI · Next.js

</div>