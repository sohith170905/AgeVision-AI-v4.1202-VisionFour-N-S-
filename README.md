# AgeVision AI — v4.1202 — VisionFour (N²S²)

> **Four Minds. One Vision.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.142.2-009688.svg)](https://fastapi.tiangolo.com/)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-Tracked-informational.svg)](https://git-lfs.github.com/)

A local-first computer vision application built with Streamlit and FastAPI for face detection, age and gender estimation, and facial expression classification. Uploaded photos and live camera frames are processed in memory on the host without sending biometric imagery to external inference APIs.

---

## 1. Project Overview

**AgeVision AI** (`v4.1202 — VisionFour (N²S²)`) combines Gated Residual Attention Networks (`GRA_Net`), a DINO-based ONNX age/gender checkpoint, an OpenCV YuNet / Haar face detection cascade, and a 7-class facial expression classifier into an interactive Light/Dark web application alongside an optional bearer-authenticated FastAPI REST backend.

---

## 2. Main Features

- **Authentication & Guest Mode**:
  - Salted `PBKDF2-HMAC-SHA256` user registration and sign-in (`services/accounts.py`) with progressive server-side authentication rate limiting and anti-enumeration responses.
  - Optional ephemeral Guest Mode for exploring workflows without writing session records to the database.
  - Optional legacy claim token verification workflow (`services/legacy_claims.py`) gated behind explicit `AGEVISION_CLAIM_SECRET` configuration.
- **Analysis Workflows (Light & Dark Themes)**:
  - **Home Dashboard**: Unified quick-launch hub, model specification summary, and processing workflow overview.
  - **Analyze Hub → Single Person Analysis**: Portrait face detection, bounding-box annotation, circular face crop, age & gender prediction with confidence/uncertainty indicators, optional expression estimation, and quality checks.
  - **Analyze Hub → Group Analysis**: Multi-face detection (`MAX_FACES = 150`) with batch emotion option, demographic breakdown charts, per-face cards, and in-memory CSV/JSON/PNG/PDF exports.
  - **Facial Emotion Detection**: Dedicated 7-class expression pipeline (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, `Surprise`) with 5-view Test-Time Augmentation (TTA) and multi-face selector.
  - **Live Camera (Live Stream & Snapshot)**: Real-time camera frame analysis (`streamlit-webrtc` / native in-memory streaming + Snapshot fallback), camera device selector, live FPS and end-to-end latency telemetry, and runtime expression toggle gated by short-lived session-bound HMAC tokens.
- **History, Settings & About AI**:
  - **History & Records**: User-scoped prediction metadata (no images persisted), date/mode filters, pagination, single-record removal, and spreadsheet-formula-safe CSV exports.
  - **Settings**: Persistent Light/Dark mode theme switcher, privacy & retention toggles (`0` / `30` / `90` days), Model Diagnostics, cache reinitialization, and authorization-gated Developer Diagnostics.
  - **About AI**: Multi-section technical documentation covering system overview, age/gender and expression models, training/dataset summary, evaluation metrics, future improvements, and Responsible AI guidelines.
- **Optional REST API (`api/main.py`)**:
  - Health endpoint (`GET /health`), model metadata (`GET /api/v1/models`), and in-memory image analysis (`POST /api/v1/analyze`) protected by bearer authentication and bounded per-client rate limiting.

---

## 3. Technology Stack

| Layer | Technologies (Pinned in `requirements.txt` / `requirements-dev.txt`) |
|---|---|
| **Runtime** | Python `3.11` (verified on `3.11.9`) |
| **Frontend & Streaming UI** | `streamlit==1.68.0`, `streamlit-webrtc==0.78.1`, `av==17.1.0` |
| **Vision & Image Processing** | `opencv-python-headless==4.12.0.88`, `Pillow==13.0.0` |
| **Deep Learning Runtime** | `onnxruntime==1.31.1`, `tensorflow==2.18.1`, `keras==3.15.1` |
| **Data & Persistence** | `numpy==2.0.2`, `pandas==2.3.3`, `SQLAlchemy==2.0.54`, `psycopg[binary]==3.3.6` |
| **REST API & Validation** | `fastapi==0.142.2`, `uvicorn==0.53.0`, `pydantic==2.13.5`, `pydantic-settings==2.15.0` |
| **Security & Auth** | `cryptography==50.0.1`, `Authlib==1.9.1`, `requests==2.34.2` |
| **Testing** | `pytest==9.1.1`, `httpx==0.28.1` |

---

## 4. System Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                       Client Browser                        │
└──────────────┬──────────────────────────────┬───────────────┘
               │ HTTP / WebSockets            │ HTTPS / WebRTC
               ▼                              ▼
┌─────────────────────────────────────────────────────────────┐
│         Streamlit Application (app.py + ui/ modules)        │
├─────────────────────────────────────────────────────────────┤
│  • Auth & Rate Limiter (services/accounts.py)               │
│  • Upload Validation & Image Hygiene (services/uploads.py)  │
│  • Quality Screening (services/quality.py)                  │
│  • Inference Orchestration (services/analysis.py,           │
│    services/face_pipeline.py, services/live_pipeline.py)    │
│  • HMAC Live Session Auth (services/live_auth.py)           │
│  • Formula-Safe Exporters (services/exports.py)             │
└──────────────┬──────────────────────────────┬───────────────┘
               │                              │
               ▼                              ▼
┌──────────────────────────────┐ ┌────────────────────────────┐
│        Face Detection        │ │     Local Model Engines    │
├──────────────────────────────┤ ├────────────────────────────┤
│ • OpenCV YuNet ONNX (2023-03)│ │ • AgeVision DINO ONNX      │
│ • Haar Cascade Fallback      │ │ • GRA_Net Compact Keras    │
│   (face_detector.py)         │ │ • Expression CNN (emotion/)│
└──────────────────────────────┘ └────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────┐
│        Metadata Persistence (SQLite / PostgreSQL)           │
│  • Salted password hashes (app_users)                       │
│  • User-scoped prediction metadata (no image storage)       │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. AI Model Specifications

All active runtime checkpoints are registered in `config/model_registry.json` and verified by cryptographic SHA-256 checksum inside approved `models/` directories before loading (`core/model_registry.py`):

| Registry Key | Display Name | File Path | Format | Input Spec | Outputs |
|---|---|---|---|---|---|
| `agevision_onnx` *(default)* | AgeVision AI | `models/faceage_dino_fp32.onnx` | ONNX | `224 × 224 RGB` (ImageNet normalized) | Age (`100` ordinal logits, `0–99`), Gender (`2` logits) |
| `gra_net_compact` | GRA_Net Compact | `models/gra_net_age_tuned.keras` | Keras | `32 × 32 RGB` (`[0, 1]`) | Gender (`2`-class softmax), Age Group (`10` decades), Age regression |
| `expression_v1` | Expression Model v1 | `models/emotion/emotion_model.keras` | Keras | `48 × 48` grayscale (`[0, 1]`) | `7` expression probabilities (`Angry`..`Surprise`) |
| `yunet` | YuNet Face Detector | `models/face_detection_yunet_2023mar.onnx` | ONNX | Dynamic RGB image | Face bounding boxes and detection confidence |

Offline/experimental checkpoints in `models/` (plus `models/emotion/expression_classes.json`) and evaluation benchmark summaries (`experiments/evaluation/acc_eval_20261108_104640/metrics.json`, `experiments/evaluation/group_eval_20261108_124335/metrics.json`) remain unmodified. Per `config/model_registry.json`, active runtime model entries mark independent checkpoint calibration `"metrics": null` (`"Age confidence is model-derived and not independently calibrated"`).

---

## 6. Project Directory Structure

```text
AgeVision-AI-v4.1202-VisionFour-N-S-/
├── .devcontainer/
│   └── devcontainer.json
├── .dockerignore
├── .env.example                       # Environment configuration template (placeholders only)
├── .gitattributes                     # Git LFS tracking patterns for *.keras, *.onnx, *.h5, *.tflite
├── .gitignore                         # Excludes secrets, DBs, private datasets, local reports, backups
├── .streamlit/
│   └── config.toml                    # Streamlit theme, CORS, XSRF, upload size, minimal toolbar
├── Dockerfile                         # Non-root python:3.11-slim container build
├── README.md
├── app.py                             # Main Streamlit web application shell & routing
├── docker-compose.yml                 # Read-only container orchestration for app and optional API
├── gra_net.py                         # GRA_Net architecture definitions
├── face_detector.py                   # Face detection and bounding-box utilities
├── pytest.ini
├── requirements.txt                   # Pinned runtime dependencies
├── requirements-dev.txt               # Development/test dependencies (pytest, httpx)
├── requirements.lock.txt              # Full verified dependency lockfile
├── run_api.ps1 / run_api.py           # Optional FastAPI launchers
├── run_app.ps1 / run_streamlit.py     # Streamlit launchers (pre-initializes TF/Keras safely)
├── run_https.py                       # Local development self-signed HTTPS wrapper
├── api/
│   └── main.py                        # FastAPI service endpoints
├── assets/                            # UI illustrations, favicon, SVG themes, and waves
├── config/
│   └── model_registry.json            # Approved model paths & SHA-256 verification registry
├── core/
│   ├── config.py                      # Release branding constants & environment config loader
│   └── model_registry.py              # Path containment & SHA-256 verification
├── data/
│   └── README.md                      # Optional dataset placement note (datasets ignored)
├── deploy/
│   ├── Caddyfile                      # HTTPS reverse proxy template (automatic TLS)
│   ├── DEPLOYMENT_SECURITY.md         # Zero-cost security & HTTPS deployment guide
│   └── nginx.conf                     # Nginx reverse proxy template
├── deployment_optimization/           # Profiling utilities & multi-user concurrency regression tests
├── docs/                              # Architecture notes, decisions, deployment docs, reports
├── emotion/                           # Emotion model loader, preprocessing, 5-view TTA, predictor
├── inference/
│   └── api_engine.py                  # Shared API inference engine
├── models/                            # Pretrained weights & labels (binary weights tracked via Git LFS)
├── notebooks/
│   └── GRA_Net_Complete_Colab.ipynb
├── scripts/
│   ├── run_api.ps1                    # Windows FastAPI service launcher
│   └── run_app.ps1                    # Windows Streamlit venv preflight launcher
├── services/                          # Auth, uploads, quality, pipelines, live HMAC auth, exports
├── test_fixtures/                     # Synthetic & multi-face test fixtures used by regression suite
├── tests/                             # Automated unit, AppTest, security, and baseline regression suites
└── ui/                                # Modular UI components, CSS themes, and motion JS helpers
```

*(Training/evaluation utility scripts at project root such as `train*.py`, `evaluate*.py`, `fine_tune*.py`, `predict.py`, `bias_analysis.py`, `metrics_cal.py`, `nearest_face.py`, `tta_eval.py`, `data_utils.py` are preserved for offline experimentation.)*

---

## 7. Installation & Setup

### Prerequisites

- **OS**: Windows 10/11, macOS, or Linux
- **Python**: `3.11` (`3.11.9` recommended)
- **Git & Git LFS**: Install [Git](https://git-scm.com/) and [Git LFS](https://git-lfs.com/) before cloning so binary model files are fetched.

### Clone & Fetch Model Weights

```powershell
git lfs install
git clone https://github.com/sohith170905/AgeVision-AI-v4.1202-VisionFour-N-S-.git
cd AgeVision-AI-v4.1202-VisionFour-N-S-
git lfs pull
git lfs ls-files
```

*(If any large weight pointer did not automatically download on clone, re-run `git lfs pull`. After pulling, verify hashes match `config/model_registry.json` via the registry test below.)*

### Virtual Environment & Dependencies

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(On macOS/Linux: `python3.11 -m venv venv && source venv/bin/activate && pip install -r requirements.txt`.)*

For running automated tests:

```powershell
pip install -r requirements-dev.txt
```

### Environment Configuration

Copy the safe template to `.env` (gitignored) and populate secrets only in your local environment or secret manager:

```powershell
Copy-Item .env.example .env
```

Key environment variables (see `.env.example` and `deploy/DEPLOYMENT_SECURITY.md`):

- `AGE_GENDER_MODEL`: Active model key (`agevision_onnx` or `gra_net_compact`)
- `DATABASE_URL`: SQLAlchemy connection string (defaults to local SQLite `data/app.db` when unset)
- `AGE_GENDER_API_KEY`: Required bearer token for enabling `api/main.py` (`503` when unset)
- `AGEVISION_CLAIM_SECRET`: Required >= 32-character secret if using legacy claim voucher verification
- `AGEVISION_LIVE_SECRET`: Optional explicit HMAC signing secret for `/_agevision/*` session capability tokens

---

## 8. Application Startup & Usage

### Start Streamlit Web UI

```powershell
.\run_app.ps1
```

Or launch directly with the virtual environment interpreter:

```powershell
python run_streamlit.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` in your browser:
1. Sign in, create an account, or select **Continue as Guest**.
2. Use the left sidebar to switch between **Home**, **Analyze** (**Single Person** / **Group Analysis**), **Facial Emotion Detection**, **Live Camera** (`Live Stream` / `Snapshot`), **History**, **Settings** (**Light** / **Dark** theme & privacy), and **About AI**.

### Start Optional FastAPI Backend

```powershell
$env:AGE_GENDER_API_KEY = "replace-with-a-strong-random-token"
.\run_api.ps1
```

- Health check: `GET http://127.0.0.1:8000/health`
- Model metadata: `GET http://127.0.0.1:8000/api/v1/models`
- Analysis endpoint: `POST http://127.0.0.1:8000/api/v1/analyze` (Bearer auth + multipart `image`)

### Local HTTPS Development (Optional Phone Camera Testing)

```powershell
python run_https.py
```

*(Uses self-signed development certificates only — see `docs/DEPLOYMENT.md` and `deploy/DEPLOYMENT_SECURITY.md` before public hosting.)*

---

## 9. Verification & Automated Testing

Run the automated test suites (`tests` and `deployment_optimization/tests`):

```powershell
pytest -v --tb=short
```

Verify model file paths and SHA-256 checksums against `config/model_registry.json`:

```powershell
pytest tests/test_ml_pipeline.py -k "registry" -v
```

---

## 10. Security, Privacy & Deployment

- **Memory-Only Visual Processing**: Uploaded images and webcam frames stay in memory and are not stored in application databases or logs (`services/uploads.py`, `services/live_pipeline.py`).
- **Hardened Endpoints & Exports**: Live camera endpoints require short-lived session-bound HMAC tokens (`services/live_auth.py`), HTML interpolations escape user strings, and CSV exports sanitize spreadsheet formulas (`services/exports.py`).
- **Production Deployment**: Container (`Dockerfile`, `docker-compose.yml`) and free HTTPS reverse proxy configs (`deploy/Caddyfile`, `deploy/nginx.conf`, `deploy/DEPLOYMENT_SECURITY.md`) bind services to loopback (`127.0.0.1`) behind TLS termination. Keep `AGEVISION_DEV_DIAGNOSTICS=0`, `AGEVISION_ENABLE_API_DOCS=0`, and real secrets out of version control.

---

## 11. Known Limitations

- Age, gender, and facial expression predictions are algorithmic visual estimates intended for demonstration and analysis only—never for employment, credit, legal, medical, or surveillance decisions.
- Poor lighting, extreme head poses, motion blur, occlusions, or very small faces reduce detection and estimation reliability; visible expressions do not represent internal emotional state.
- Built-in rate limiters (`AuthRateLimiter` and FastAPI limiters) store counters in single-process memory; multi-worker deployments require reverse-proxy or shared external rate limiting.
- Docker daemon execution was not verified locally in environments without Docker installed; container startup should be validated in the target Docker host.

---

## 12. Team, License & Acknowledgements

- **Release Branding**: `AgeVision AI · v4.1202 — VisionFour (N²S²)`
- **Tagline**: *Four Minds. One Vision.*
- **License**: This repository does not currently include an open-source license file. All rights are reserved by the repository owner. Contact the repository maintainer for reuse permissions.
- **Acknowledgements**: Built using [Streamlit](https://streamlit.io/), [FastAPI](https://fastapi.tiangolo.com/), [ONNX Runtime](https://onnxruntime.ai/), [TensorFlow / Keras](https://www.tensorflow.org/), OpenCV Zoo YuNet, and the architectural scaffold inspired by Garain et al. (*"GRA_Net: A Deep Learning Model for Classification of Age and Gender From Facial Images"*, IEEE Access, 2021).
