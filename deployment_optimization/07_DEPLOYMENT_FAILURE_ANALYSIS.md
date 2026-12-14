# 07. Deployment Failure Analysis

This document explains why the deployed AgeVision AI Streamlit application crashes, stalls, or becomes unavailable (`503` / WebSocket disconnect / container restart) when **2–3 users simultaneously upload images and run AI predictions**, distinguishing **confirmed causes**, **potential / environment-dependent causes**, and **non-reproduced hypotheses**.

---

## 1. Confirmed Root Causes of Multi-User Unavailability

### Cause 1 (Primary): Container OOM Termination (`SIGKILL`) Under Co-Resident ONNX + TF + High-Res Image Buffers
- **Exact files**:
  - [config/model_registry.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/config/model_registry.json#L7) (sets default model to `agevision_onnx` = `1.22 GB` FP32 ONNX)
  - [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L6143-L6169) (`load_clientscan_model`)
  - [emotion/model_loader.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/model_loader.py#L25-L64) (`load_emotion_assets`)
  - [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L6211-L6228) (`detect_group_faces` — full-resolution YuNet without downscaling)
  - [emotion/preprocessing.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/preprocessing.py#L14-L30) (`preprocess_face` — full-frame RGB->BGR conversion per face)
  - [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L9635-L9648) (`_run_staged_analysis_pipeline` + `st.session_state` bundle retention)
- **Measured Evidence**:
  - Idle `streamlit run app.py` with `3` WebSocket clients: `121.27 MB` RSS (`575.63 MB` private).
  - Loading default `AgeVision DINO ONNX` (`1.22 GB`): **`1,245.36 MB` RSS** (`1,705.84 MB` private).
  - Loading `Expression CNN` (`TensorFlow 2.18.1`) alongside `AgeVision ONNX`: **`1,652.21 MB` RSS** (`2,557.89 MB` private).
  - Concurrent `multi_face.jpg` (`1024×768`, `8` faces) with emotion: `1,832.49 MB` (`2` users), `1,874.47 MB` (`3` users), `1,946.41 MB` (`5` users) RSS — and **`2,791 MB`–`2,964 MB` committed private memory**.
  - Processing a single `12 MP` (`4000×3000`) photo (well below `MAX_IMAGE_PIXELS = 40 MP`): spikes **`+901.18 MB` RSS** (`95.84 MB -> 997.02 MB`) from preprocessing & full-resolution YuNet alone!
- **Why 2–3 Users Trigger the Crash**:
  - On Streamlit Community Cloud (typically `~1 GB` on legacy/small containers, `~2.7 GB` cgroup limit on modern Community Cloud containers), `1` user with small test photos stays near or under `~1.8 GB` RSS (or fails if Emotion is enabled on a `1 GB` instance).
  - When **2–3 users simultaneously upload realistic `4–12 MP` photos**, concurrent full-res YuNet buffers (`~500–900 MB`), `emotion/preprocessing.py` full-frame RGB->BGR copies, `services/quality.py` `CV_64F` Laplacians, ORT/TF inference tensors, and `st.session_state` image/annotated PNG caches push total container memory over **`2.7–3.5+ GB`**, triggering the Linux OOM killer (`SIGKILL`), which crashes the single Streamlit server process and disconnects **all** users at once.

### Cause 2 (Primary): CPU Saturation, Thread Oversubscription & Abandoned Timeout Threads
- **Exact files**:
  - [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L6157-L6165) (`intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))`)
  - [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L8926-L8938) (`_run_with_timeout`)
  - [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L9020-L9358) (`LiveInferenceProcessor`)
- **Measured Evidence**:
  - On `16` local cores, 1 `8`-face `AgeVision ONNX` pass requires `16.6–27.0` CPU-seconds (`effective_cores_used = 3.98`).
  - Simultaneous users scale latency nearly linearly (`4.18 s` -> `7.30 s` -> `10.23 s` -> `16.37 s` across `1 -> 2 -> 3 -> 5` users even on 16 cores).
- **Why Cloud Containers Become Unavailable**:
  - Streamlit Community Cloud containers typically provide **`1`–`2` shared vCPUs**. Running `2–3` concurrent `8`-face DINO ViT ONNX requests (`3 × 16.6 s ≈ 50 s` pure CPU, plus ORT/TF thread context-switching overhead) pushes request latency past `60 s`.
  - `_run_with_timeout()` (`app.py:8938`) calls `executor.shutdown(wait=False)` after `60 s` — **the C++ ONNX/TF inference thread cannot be cancelled**, so it continues burning CPU and holding RAM while the user sees a timeout error and clicks **Retry**, compounding CPU/RAM exhaustion and starving Streamlit's health-check / WebSocket heartbeat loop.
  - A single active WebRTC `LiveInferenceProcessor` stream consumed `4.03` cores (`45.59 s` CPU in `11.32 s` wall for `30` `720p` frames) locally; on a `1–2` vCPU cloud container, even 1 active live stream freezes the UI for other users.

### Cause 3: Native C++ Crash in Optional FastAPI Path (`inference/api_engine.py`)
- **Exact file**: [inference/api_engine.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/inference/api_engine.py#L63-L68, L143)
- **Measured Evidence**: Confirmed reproducible `Windows fatal exception: access violation` and `code 0xc0000374` (heap corruption) under 5 concurrent threads calling `api_engine.analyze()` on mixed-resolution images (`single_face.jpg` + `multi_face.jpg`), caused by concurrent `detector.setInputSize()` / `detector.detect()` on the shared `cv2.FaceDetectorYN` without a lock. Additionally, `api_engine.py:143` reloads `emotion_model.keras` uncached on every request.

### Cause 4: Cross-Session Live Camera Interference
- **Exact file**: [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L8467-L8491, L9025, L9057, L9303)
- **Verified Mechanism**: `LiveInferenceProcessor.latest_instance` is a process-wide class attribute; any other user loading any page besides `"📷 Live Camera"` invokes `_stop_live_webrtc_worker()`, killing an active user's live camera stream processor.

---

## 2. Streamlit Community Cloud Specific Limitations

| Platform Constraint | Impact on AgeVision AI |
|---|---|
| **RAM ceiling (~1 GB legacy / ~2.7 GB cgroup limit)** | `AgeVision ONNX` alone (`1.25 GB` RSS / `1.71 GB` private) + `Expression CNN` (`+405 MB` RSS / `+852 MB` private) leaves almost zero headroom for 2–3 concurrent uploads (`+300–900 MB` each). |
| **Shared CPU (typically 1–2 vCPUs)** | Sequential DINO ViT ONNX (`~2–3 s` CPU per face) × 8 faces × 3 users causes `30–60+ s` stalls, WebSocket timeouts, and `/_stcore/health` unresponsiveness. |
| **Single Python process / no horizontal autoscaling** | All connected users share one process RAM pool, one GIL, and one ORT/TF thread pool; one OOM event kills all active sessions simultaneously. |
| **Ephemeral filesystem & Git LFS cloning** | `models/` contains `1.22 GB` `faceage_dino_fp32.onnx` plus `~1.12 GB` of 12 unused `.keras` files (`~2.34 GB` total LFS tracked in `git ls-files models/`). SQLite `data/app.db` writes do not persist across container redeploys/restarts. |
| **WebRTC NAT/TURN & Cloud Proxy Limits** | `APP_CONFIG.camera_stun_url` defaults to empty (`{"iceServers": []}` at `app.py:11812`); without STUN/TURN servers, remote browser WebRTC fails behind NAT, and server-side video processing overwhelms cloud vCPU. |

---

## 3. Distinction of Findings

### Confirmed Problems (Observed in Code & Reproduced/Measured Locally)
1. **Huge baseline RAM (`1.25–1.79 GB` RSS, `1.71–2.70 GB` private)** from `faceage_dino_fp32.onnx` (`1.22 GB`) + TensorFlow co-residency (`emotion_model.keras`).
2. **Massive preprocessing RAM spikes (`+901 MB` RSS on `12 MP`)** from unscaled full-res YuNet (`app.py:6224-6226`), per-face full-frame RGB->BGR copies (`emotion/preprocessing.py:27`), `CV_64F` Laplacian (`services/quality.py:24`), and redundant decode/draw/PNG passes (`app.py:9636, 9897, 10157, 11704, 11727`).
3. **Linear latency explosion & CPU saturation (`4.18 s -> 16.37 s` across 1–5 users locally)** with unthrottled concurrent ONNX/TF threads + non-cancellable `_run_with_timeout` threads (`app.py:8926`).
4. **Native C++ crash (`0xc0000374` heap corruption)** in `inference/api_engine.py:68` under concurrent multi-resolution YuNet calls + uncached `load_emotion_assets()` at `api_engine.py:143`.
5. **Cross-session `LiveInferenceProcessor.latest_instance` termination bug** (`app.py:8488, 9025`).
6. **`postScriptGC = false`** (`.streamlit/config.toml:18`) + private `_clean_problem_modules` monkeypatch (`app.py:27-39`), retaining Python cycles between reruns and relying on undocumented Streamlit internals.
7. **Per-session `st.session_state` retention** of full-resolution `PIL.Image` + `annotated` + `cropped_faces` (`_cached_single_bundle`, `_cached_group_bundle`, `emotion_*_cache`, `live_snapshot_*`).

### Potential Problems (Confirmed Risk Pattern in Code, Dependent on Cloud Load / Hardware)
1. **SQLite `DELETE` journal lock errors** (`OperationalError: database is locked`) under high simultaneous registered-user history writes + retention cleanup (`data/app.db` uses `journal_mode=delete`, `busy_timeout=5000`).
2. **PBKDF2-HMAC (`600,000` iterations) CPU contention** during simultaneous sign-ins/registrations on a 1 vCPU container.
3. **Git LFS / disk exhaustion during Streamlit Community Cloud build** due to `~2.34 GB` of model binaries tracked in `models/`.
4. **Orphaned background WebRTC threads (`LiveInferenceProcessor.close()`)** if users repeatedly start/stop streams without `thread.join()`.

### Problems Investigated & NOT Reproduced / Ruled Out as Primary Root Cause
1. **Streamlit `@st.cache_resource` reloading models on every rerun or concurrent cold miss**: **Ruled out** in `app.py` — `model_loading_profiler.py` confirmed `@st.cache_resource` executes cold loads exactly once (`1` invocation across `3` simultaneous cold threads) and reuses cached models across reruns. *(Only `inference/api_engine.py:143` lacks caching for emotion.)*
2. **Unbounded memory leak in ONNX/TF repeated inference alone**: Over 25 full multi-face iterations (`repeated_predictions`), Python `tracemalloc` stayed bounded (`1.27 MB` after `gc.collect()`) and native RSS grew modestly (`+17.1 MB` over 25 runs, `+11.3 MB` over 30 `gra_net` calls) before plateauing, meaning **concurrent peak spikes and baseline footprint** — not a runaway per-request leak — drive the 2–3 user crash.
3. **Emotion TTA-5 tensor size**: At `48×48×1`, the 5-view batch adds negligible RAM (`~14.5 MB` process delta for 8 faces); the real emotion memory culprit is `emotion/preprocessing.py` copying the full-resolution source image per face.
