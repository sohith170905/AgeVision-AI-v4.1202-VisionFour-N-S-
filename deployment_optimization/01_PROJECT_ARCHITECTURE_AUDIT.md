# 01. Project Architecture Audit

## 1. Repository & Runtime Overview

- **Repository**: `https://github.com/sohith170905/Age-and-Gender-AI.git`
- **Checked-out branch**: `realworld-upgrade` (with local uncommitted edits in `.streamlit/config.toml`, `api/main.py`, `app.py`, `services/tracking.py`)
- **Primary entrypoints**:
  - **Streamlit UI**: [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py) (`13,188` lines, `609,660` bytes)
  - **Optional FastAPI REST API**: [api/main.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/api/main.py) (`193` lines) backed by [inference/api_engine.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/inference/api_engine.py) (`156` lines)
- **Container & Deployment Config**:
  - [Dockerfile](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/Dockerfile): `python:3.11-slim`, runs `streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true` as non-root `appuser`.
  - [docker-compose.yml](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/docker-compose.yml): Single Streamlit container + optional `api` profile container, read-only rootfs, `/tmp` tmpfs `256m`, `./models:/app/models:ro`.
  - [.streamlit/config.toml](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/.streamlit/config.toml): `maxUploadSize = 16`, `fileWatcherType = "none"`, `runner.postScriptGC = false`, `client.showErrorDetails = "full"`.
  - [.gitattributes](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/.gitattributes): Configures Git LFS for `*.keras`, `*.onnx`, `*.h5`, `*.tflite`.

## 2. Execution Architecture Diagram

```text
Browser / Client (HTTP + WebSocket + WebRTC)
   │
   ▼
Streamlit Server Process (app.py, single Python process, multi-thread ScriptRunners)
   ├── Top-of-script monkeypatch (app.py:27-39): disables _clean_problem_modules() clear_session()
   ├── Global CSS & Auth Gate (app.py:146-5865, 7617-7893)
   ├── Lazy Dashboard Imports (app.py:7899-7922): altair, cv2, numpy, pandas, sqlalchemy, PIL, emotion.*, services.*
   ├── @st.cache_resource Singletons (shared process-wide across ALL user sessions):
   │     ├── load_clientscan_model()  -> ORT InferenceSession (models/faceage_dino_fp32.onnx, 1,219,158,136 B)
   │     ├── load_model()             -> TF/Keras model (models/gra_net_age_tuned.keras, 55,392,357 B)
   │     ├── load_group_face_detector()-> cv2.FaceDetectorYN (models/face_detection_yunet_2023mar.onnx, 232,589 B)
   │     ├── load_face_detector()     -> cv2.CascadeClassifier (Haar XML fallback)
   │     ├── cached_emotion_predictor()-> EmotionPredictor + TF/Keras model (models/emotion/emotion_model.keras, 5,116,389 B)
   │     └── cached_database_engine() -> SQLAlchemy Engine (SQLite data/app.db or DATABASE_URL)
   ├── Page Handlers:
   │     ├── Home, Analyze (Hub / Single Person / Group Analysis), Facial Emotion Detection
   │     ├── Live Camera (Snapshot + streamlit-webrtc LiveInferenceProcessor)
   │     └── History (Records / Analytics / Emotion History), Settings, About AI
   └── Per-Session State (st.session_state):
         ├── Auth/guest flags, uploaded file keys, cached image/prediction bundles
         └── Guest prediction/emotion history lists (capped at 1000 rows)
```

## 3. Core Subsystems & Traced Execution Paths

### 3.1 Configuration & Model Registry
- [core/config.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/core/config.py): Loads environment-backed limits (`max_upload_bytes = 16 MiB`, `max_image_pixels = 40_000_000`, `max_faces = 80`, `max_batch_images = 5`, `camera_frame_interval = 5`, `camera_max_width = 640`, `camera_max_height = 480`).
- [core/model_registry.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/core/model_registry.py) & [config/model_registry.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/config/model_registry.json): Sets `"default_age_gender_model": "agevision_onnx"`, mapping:
  - `agevision_onnx` -> `models/faceage_dino_fp32.onnx` (`1,219,158,136` bytes ≈ `1,162.68 MiB`)
  - `gra_net_compact` -> `models/gra_net_age_tuned.keras` (`55,392,357` bytes ≈ `52.83 MiB`)
  - `expression_v1` -> `models/emotion/emotion_model.keras` (`5,116,389` bytes ≈ `4.88 MiB`)
  - `yunet` -> `models/face_detection_yunet_2023mar.onnx` (`232,589` bytes ≈ `0.22 MiB`)

### 3.2 Streamlit Application Lifecycle (`app.py`)
1. **Monkeypatch on import/rerun (`app.py:27-39`)**: Replaces `streamlit.runtime.scriptrunner.script_runner._clean_problem_modules` with a wrapper that only closes `matplotlib.pyplot`, intentionally bypassing Streamlit's default `keras.backend.clear_session()` call so active Keras sessions (including Live Camera background threads) are not torn down between script reruns.
2. **Auth Gate (`app.py:132-145, 7617-7893, 8288-8289`)**: Users either register/sign in via [services/accounts.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/services/accounts.py) (PBKDF2-HMAC-SHA256 with `600,000` iterations against `app_users`) or enter Guest Mode (`_start_guest_session`). If neither is active, `_render_auth_entry()` ends with `st.stop()`.
3. **Global CSS & Lazy Imports (`app.py:174-5865, 7899-7922, 8292-8298`)**: On every authenticated/guest rerun, `app.py` injects ~5,400 lines of CSS into the page, calls `enforce_consent_gate()`, calls `_load_dashboard_dependencies()`, and calls `apply_retention_cleanup()`.
4. **Backend Selection (`app.py:8817-8827`)**: Resolves `selected_backend = "clientscan"` when `"AgeVision AI"` (`agevision_onnx`) is active (default whenever `models/faceage_dino_fp32.onnx` exists).

### 3.3 Image Upload & Age/Gender Pipeline
- **Single Person (`app.py:9651-10190`)** & **Group Analysis (`app.py:10193-10722`)**:
  - Both use `_run_staged_analysis_pipeline()` (`app.py:9460-9648`), which:
    1. Pre-resolves `load_group_face_detector()` and `load_clientscan_model()` (or `load_model()`) on the script thread.
    2. Calls `_run_with_timeout(_stage_decode_and_detect, timeout_s=...)` (`app.py:8926-8938`), spawning a 1-worker `ThreadPoolExecutor` per stage.
    3. Decodes bytes in memory via `services.uploads.decode_image()` (EXIF transpose, RGB conversion, 16 MB / 40 MP bounds).
    4. Runs `detect_group_faces(img)` (`app.py:6211-6293`), which converts RGB -> full-res BGR NumPy array and acquires global `_YUNET_LOCK` (`app.py:6193`) around `detector.setInputSize((width, height))` + `detector.detect(bgr)`. Falls back to `detect_faces(img)` (3-pass Haar cascade at `app.py:6299-6454`) only if YuNet fails to load.
    5. Caps boxes at `MAX_FACES = 80` (`single_face_only=True` errors if `len(faces) > 1`).
    6. Calls `_run_with_timeout(_stage_predict_age_gender, ...)`: loops sequentially per face, calling `crop_with_padding(image, box, padding=0.20)` then `predict_face(...)`:
       - **`clientscan` (`predict_clientscan_face`, `app.py:6804-6856`)**: Re-crops from `source_image` with `padding=0.10`, converts to RGB, resizes with Bicubic to `224x224`, applies ImageNet normalization into `(1, 3, 224, 224)` float32 NCHW, executes `session.run(None, {input_name: tensor})`, and decodes 100 CORAL cumulative age logits + 2 gender logits.
       - **`gra_net` (`predict_face`, `app.py:6859-7161`)**: Resizes `32x32` RGB `[0, 1]` `(1, 32, 32, 3)` float32 and calls `model.predict(x, verbose=0)`.
    7. Optionally runs emotion prediction (`cached_emotion_predictor()` -> `_run_with_timeout(emotion_predictor.predict(...))`).
    8. Runs `services.quality.image_quality()` and `face_quality()`, re-crops all faces at `padding=0.20` (`app.py:9635`), renders full-res `draw_detections()` (`app.py:9636`), and stores the entire result dictionary (including `image`, `cropped_faces`, `annotated`) in `st.session_state["_cached_single_bundle"]` or `st.session_state["_cached_group_bundle"]`.
    9. During render, `app.py` calls `draw_detections()` a second time (`app.py:9897`, `app.py:10489`), encodes full-res `annotated` to PNG bytes on every rerun (`app.py:10157`, `app.py:10689`), and in Group Analysis encodes every face crop to base64 PNG (`app.py:10523`).

### 3.4 Facial Emotion Detection Pipeline (`emotion/`)
- [emotion/model_loader.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/model_loader.py): Verifies SHA-256 of `models/emotion/emotion_model.keras` (`1,244,135` params, `(48, 48, 1)` -> `7`), imports `tensorflow`, calls `tf.keras.models.load_model(..., compile=False)`, and warms once on `np.zeros((1, 48, 48, 1))`.
- [emotion/preprocessing.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/preprocessing.py): `preprocess_face(image, bbox)` converts the **entire source `image` to RGB then `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`** before slicing `bgr[y1:y2, x1:x2]`, converting to grayscale, and resizing with `INTER_AREA` to `48x48`.
- [emotion/tta.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/tta.py): `build_input_batch(..., mode=TTA5)` builds a `(5, 48, 48, 1)` float32 NHWC batch (original, horizontal flip, `-4°` PIL rotate, `+4°` PIL rotate, `(1,1,47,47)` zoom resize).
- [emotion/predictor.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/predictor.py): Loops per face (`for face_id, bbox in enumerate(face_boxes)`), calls `preprocess_face` + `build_input_batch`, acquires `self._model_lock` (`threading.RLock()`), and calls `self.model.predict(batch, batch_size=len(batch), verbose=0)`.

### 3.5 Live Camera & WebRTC (`app.py:9009-9367, 11413-12034`, `services/tracking.py`)
- **Snapshot Mode**: Uses `st.camera_input(..., resolution="720p")`, decodes `image_bytes` once at `app.py:11704`, then calls `analyze_uploaded_image(image_bytes, ...)` at `app.py:11727` (decoding `image_bytes` a second time), optionally runs `EmotionPredictor` TTA-5, draws overlays via `ui.live_camera_ui.draw_live_camera_detections()` (converting to RGBA + `Image.alpha_composite`), and stores raw bytes + decoded image + annotated image in `st.session_state`.
- **Live Stream Mode**: Uses `streamlit_webrtc.webrtc_streamer(..., async_processing=True)` with `LiveInferenceProcessor` (`app.py:9020-9358`):
  - Spawns 2 daemon threads per processor instance (`AgeVisionLiveDetect` and `AgeVisionLiveAttr`).
  - `recv(frame)` converts every video frame to RGB (`frame.to_ndarray`), copies it (`rgb.copy()`), runs `draw_live_camera_detections()` (RGBA alpha composite on every frame), and converts back to `av.VideoFrame`.
  - Sets class-level `LiveInferenceProcessor.latest_instance = self` (`app.py:9057, 9303`); any user rendering any page other than `"📷 Live Camera"` triggers `_stop_live_webrtc_worker()` (`app.py:8487-8488`) -> `LiveInferenceProcessor.stop_latest()`.
  - Two `@st.fragment(run_every=0.5)` loops refresh metrics and result cards every `500 ms` while playing.

### 3.6 Database & Session State (`app.py:7371-7490, 8037-8287`, `services/accounts.py`)
- `cached_database_engine()` caches a SQLAlchemy `Engine` pointing to `DATABASE_URL`, `st.secrets["database"]["url"]`, or local `sqlite:///data/app.db`.
- No SQLite `PRAGMA journal_mode=WAL` is configured (`data/app.db` uses `journal_mode=delete` with `busy_timeout=5000`).
- Registered users persist metadata (`prediction_history`, `emotion_prediction_history`, `user_consent`, `user_preferences`, `app_users`, `legacy_account_claims`). Guest users store up to 1,000 rows in `st.session_state`.

### 3.7 Optional FastAPI Service (`api/main.py`, `inference/api_engine.py`)
- Independent of Streamlit; caches `load_engine` (`@lru_cache(maxsize=2)`) and `load_detector` (`@lru_cache(maxsize=1)`).
- Reads request body entirely into memory (`_MAX_BYTES + 128_000`) to avoid disk spooling.
- Runs `analyze()` synchronously per request (note: `load_detector()` creates a YuNet instance *without* `_YUNET_LOCK` around `detector.setInputSize` / `detector.detect` in `inference/api_engine.py:63-68`!).
