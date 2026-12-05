# NeuroSight-T2

End-to-end research platform that classifies **ADNI Axial T2-FLAIR** brain MRIs into **CN** (Cognitively Normal), **MCI** (Mild Cognitive Impairment) and **AD** (Alzheimer's Disease), with live **Grad-CAM** explainability in a dark-mode clinical web UI.

> **Research use only. Not a medical device.** See [Disclaimer](#clinical-research-disclaimer).

## Overview

| Item | Detail |
| :--- | :--- |
| Dataset | ADNI (LONI IDA, approved access), harmonized Axial T2-FLAIR: 741 scans: CN 163, MCI/EMCI/LMCI 476, AD 102 |
| Input | 2.5D axial multi-slice: 3 consecutive middle slices `[z-1, z, z+1]` stacked as 3 channels, 224×224 |
| Models | ImageNet-pretrained **ResNet-18** (baseline), **ResNet-50** (primary); head `fc = Dropout(0.3) → Linear(3)` |
| Explainability | Grad-CAM on `layer4[-1]`, returned as heatmap and overlay |
| Backend | FastAPI (Python 3.11, `uv`, CPU PyTorch) |
| Frontend | Next.js 14.2 (App Router, TypeScript strict), Tailwind, Recharts |
| Training | Kaggle GPU T4 (single GPU) |

### Zero-leakage pipeline

* Train / val / test = **70 / 15 / 15**, stratified by **Subject ID (`subject_id` / PTID)**, seed `42`.
* A hard `LeakageError` aborts the split if any `subject_id` or `image_id` appears in more than one partition.
* Training (`ml/`) and inference (`backend/`) both import `shared/preprocessing.py` and `shared/gradcam_utils.py`; preprocessing and the ResNet head are never re-implemented.
* Raw imaging data, CSVs and checkpoints are Git-ignored and excluded from Docker images.

## Architecture

```text
 ┌────────────────────┐  .nii/.nii.gz/.png/.jpg   ┌─────────────────────────────────────────┐
 │ Next.js 14 (:3000) │ ────────────────────────► │ FastAPI (:8000)                         │
 │ UploadZone         │   POST /api/predict       │  backend/main.py  (routes, error map)   │
 │ GradCamViewer      │ ◄──────────────────────── │  backend/inference.py (InferenceService)│
 │ ProbabilityChart   │   probs + Grad-CAM b64    │        │                                │
 │ MetricsTab         │   GET /api/metrics        │        ▼                                │
 │ (polls /health)    │   GET /health             │  shared/preprocessing.py  ◄── ml/       │
 └────────────────────┘                           │  shared/gradcam_utils.py  ◄── ml/       │
                                                  │        ▲                                │
                                                  │  backend/artifacts/ (bind mount, ro)    │
                                                  │   resnet_t2_best.pt · test_metrics.json │
                                                  │   preprocessing_config.json             │
                                                  └─────────────────────────────────────────┘
           Kaggle GPU T4: notebooks/kaggle_runner.ipynb → ml/train_resnet.py → artifacts
```

## Quickstart

### Option A: Docker Compose (one command)

```bash
cp .env.example .env            # optional; Compose injects its own env
docker compose up --build
```

* UI: http://localhost:3000
* API: http://localhost:8000/health
* Without `backend/artifacts/resnet_t2_best.pt` the API starts degraded (`model_loaded: false`, `/api/predict` → `503`); the UI shows an amber banner.

### Option B: Local development (WSL)

```bash
# Backend (Python 3.11, CPU-only PyTorch)
cp .env.example .env
uv sync
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Frontend (Node 20), second terminal
cd frontend
cp .env.local.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm ci
npm run dev
```

## Training on Kaggle (GPU T4)

1. Obtain ADNI Axial T2-FLAIR data through LONI IDA and upload to a **private** Kaggle dataset. Do not commit or publish ADNI data.
2. Open `notebooks/kaggle_runner.ipynb` with the GPU T4 accelerator (single GPU, no `DataParallel`).
3. The notebook runs, in order: `ml/metadata_filter.py` → `ml/dataset_split.py` (subject-level split + leakage check) → `ml/train_resnet.py` (ResNet-18 and ResNet-50).
4. Download the outputs and place them in `backend/artifacts/`:

| Artifact | Purpose |
| :--- | :--- |
| `resnet_t2_best.pt` | Best checkpoint (loaded with `weights_only=True`; backbone and class-order validated) |
| `test_metrics.json` | Served verbatim by `/api/metrics` |
| `preprocessing_config.json` | Already tracked; must match the training `PreprocessConfig` |

With Compose, the folder is bind-mounted read-only, so just restart the backend to pick up new weights: `docker compose restart backend`.

## REST API

Base URL: `http://localhost:8000`. All errors return `{"detail": "<message>"}`.

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | GET | Liveness and model state (`200` even when `model_loaded: false`) |
| `/api/predict` | POST | Multipart upload (`.nii`, `.nii.gz`, `.png`, `.jpg`, `.jpeg`; ≤ 100 MB). Returns class probabilities `[CN, MCI, AD]`, predicted stage, latency, `slice_index`, `original_slice_b64`, `heatmap_only_b64` (plain base64 PNG, no `data:` prefix). Full schema: `backend/schemas.py` |
| `/api/metrics` | GET | Raw `test_metrics.json` (`200`) or `404` if absent |

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/api/predict -F "file=@scan.nii.gz"
```

| Status | Cause |
| :--- | :--- |
| `400` | Invalid axial `slice_index` |
| `413` | Upload > 100 MB |
| `415` | Unsupported file format |
| `422` | Corrupt image or empty upload |
| `503` | Model weights not loaded |
| `500` | Config / checkpoint / internal error |

## Tests

```bash
uv run pytest -v        # 88 backend/ML tests
cd frontend && npx tsc --noEmit && npm run build
```

## Clinical Research Disclaimer

NeuroSight-T2 is an academic research prototype. It is **not** a medical device, has not been clinically validated, and must not be used for diagnosis, screening, treatment decisions, or any patient-care purpose. Grad-CAM maps show regions influencing a model output, not causal pathology. ADNI data is governed by the ADNI Data Use Agreement; no ADNI data is distributed with this repository.

## Roadmap (Phase 2, out of scope for v1)

* 3D volumetric CNNs (MONAI)
* Vision Transformers
* Longitudinal progression forecasting
* Multimodal fusion with clinical/tabular data