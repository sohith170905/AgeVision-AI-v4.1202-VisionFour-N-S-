# 10. Final Audit Report — AgeVision AI Concurrent User Deployment Optimization

**Project**: AgeVision AI (`https://github.com/sohith170905/Age-and-Gender-AI`, branch `realworld-upgrade`)
**Status**: P0–P3 optimizations implemented and verified against the initial read-only baseline audit (**zero model weights, architectures, thresholds, schemas, or API contracts altered**)
**Local Test Environment**: Windows (`Python 3.11.9`, `16` logical CPUs, `16 GiB` host RAM; includes constrained `1`-vCPU affinity subprocess tests)

---

## 1. Executive Summary & Root Cause Findings

When **2–3 users simultaneously upload images and trigger AI predictions** in the deployed Streamlit application, crashes and `503` / unresponsiveness stem from a combination of **static model RAM baseline + per-upload full-resolution image memory spikes + unthrottled multi-core CPU saturation**:

1. **Co-Resident Model Memory Floor Near Container Limit (`1.65–1.79 GB` RSS / `2.56–2.70 GB` Private)**:
   - The default age/gender model (`agevision_onnx`: `models/faceage_dino_fp32.onnx`, `1,219,158,136 B` on disk) consumes **`1,245.36 MB` RSS** (`1,705.84 MB` private) on load.
   - Triggering facial expression analysis (`expression_v1`: `emotion_model.keras`) imports TensorFlow `2.18.1` + Keras `3.15.1` alongside ONNX Runtime, raising steady-state RSS to **`1,652.21 MB`** (`2,557.89 MB` private) and single `8`-face group inference peak RSS to **`1,785.74 MB`** (`2,700.77 MB` private).
2. **Unbounded Full-Resolution Preprocessing Spikes (`+901.18 MB` RSS on a Single `12 MP` Upload)**:
   - `detect_group_faces()` (`app.py:6211-6228`) runs OpenCV YuNet at native upload resolution (up to `MAX_IMAGE_PIXELS = 40 MP`), unlike `detect_faces()` (`app.py:6313`, which scales down to `1600 px`). On a `4000×3000` (`12 MP`) image with `80` faces, preprocessing alone (YuNet + per-face full-frame RGB->BGR conversion in `emotion/preprocessing.py:27` + `CV_64F` Laplacian in `services/quality.py:24` + RGBA `alpha_composite`) spiked RSS from `95.84 MB` to **`997.02 MB`** (`+901.18 MB`).
   - Across **2–3 simultaneous users uploading normal camera photos** plus per-session `st.session_state` caches retaining full-res PIL `Image` + `annotated` + `cropped_faces`, combined RAM exceeds Streamlit Community Cloud's `~1 GB`–`2.7 GB` container memory limit, triggering a Linux OOM kill (`SIGKILL`) that drops all connected users.
3. **CPU Saturation, Thread Oversubscription & Abandoned Timeout Threads**:
   - Each `8`-face `AgeVision ONNX` pass requires `16.6–27.0` CPU-seconds (`~4` effective cores per user via `intra_op_num_threads = min(4, cpu_count)`).
   - Without an inference concurrency semaphore, `2–5` concurrent requests launch parallel ONNX Runtime + TensorFlow Eigen thread pools, scaling wall latency from `4.18 s` (`1u`) to `16.37 s` (`5u`) locally on `16` cores — which projects to **`30–60+ s`** on `1–2` vCPU cloud containers, hitting `_run_with_timeout(..., timeout_s=60.0)` (`app.py:8926`). Because `executor.shutdown(wait=False)` cannot cancel native C++ ONNX/TF calls, timed-out inference threads remain running and pile up on retries while starving `/_stcore/health`.
4. **Confirmed Native C++ Crash in FastAPI Engine (`inference/api_engine.py:67-68`)**:
   - Concurrent multi-resolution calls to `inference/api_engine.analyze()` triggered a reproducible native heap corruption crash (`0xc0000374` / access violation at `inference/api_engine.py:68`) because `detect()` mutates the shared `cv2.FaceDetectorYN` object via `setInputSize()` + `detect()` without a mutex. `api_engine.py:143` also reloads `emotion_model.keras` uncached on every request.
5. **Confirmed Cross-Session Live Camera Bug (`app.py:8488, 9025, 9057, 9303`)**:
   - `LiveInferenceProcessor.latest_instance` is stored as a process-wide class attribute, and any user navigating any page other than `"📷 Live Camera"` invokes `_stop_live_webrtc_worker()`, shutting down another active user's WebRTC stream processor.

---

## 2. Exact Files Responsible for Identified Problems

| File & Lines | Mechanism / Issue |
|---|---|
| [config/model_registry.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/config/model_registry.json#L7, L48-L55) | Configures `1.22 GB` `faceage_dino_fp32.onnx` as default backend |
| [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L6143-L6169, L6211-L6228) | Loads `1.22 GB` ONNX with `intra_op_num_threads=4`; runs full-resolution YuNet without downscaling |
| [emotion/preprocessing.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/preprocessing.py#L14-L30) | Converts full-res image RGB->BGR on every face inside multi-face loops |
| [services/quality.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/services/quality.py#L15-L46) | Full-res `CV_64F` Laplacian + full-res `np.asarray(image.convert("RGB"))` per face |
| [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L8926-L8938) | `_run_with_timeout` creates per-stage `ThreadPoolExecutor` and abandons un-cancellable C++ worker threads on timeout |
| [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L9635-L9648, L9849, L9897, L10157, L10395, L10489, L10523, L10689, L11142-L11166) | Retains full-res `PIL.Image` + `annotated` + `cropped_faces` in `st.session_state`; re-draws `annotated` and re-encodes PNGs on every rerun |
| [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L11704, L11727) | Double-decodes snapshot `image_bytes` in Live Camera Snapshot mode |
| [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L8467-L8491, L9020-L9358) & [ui/live_camera_ui.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/ui/live_camera_ui.py#L58-L180) | Global `LiveInferenceProcessor.latest_instance` cross-session kill bug; `4.03`-core WebRTC load + full-frame RGBA `alpha_composite` per frame |
| [.streamlit/config.toml](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/.streamlit/config.toml#L17-L18) & [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L27-L39) | `postScriptGC = false` defers Python cyclic GC; private `_clean_problem_modules` monkeypatch |
| [inference/api_engine.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/inference/api_engine.py#L63-L68, L143) | Missing mutex around `cv2.FaceDetectorYN` (`0xc0000374` crash); uncached `load_emotion_assets()` per request |
| [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L7391-L7393) & [data/app.db](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/data/app.db) | SQLite uses `journal_mode=delete` without `WAL`, serializing writes under multi-user persistence |

---

## 3. Memory Consumption Measurements

Measured via [memory_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/memory_profiler.py) -> [memory_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/memory_profile.json):

| Checkpoint | RSS / Working Set (MB) | Peak RSS (MB) | Private Committed (MB) |
|---|---:|---:|---:|
| Bare Python 3.11 | `24.89` | `24.89` | `15.59` |
| Live `streamlit run app.py` after `/_stcore/health` | `63.82` (`59.14` server + `4.68` stub) | `81.05` | `48.87` |
| Live `streamlit run app.py` with `3` WebSocket sessions | `121.27` (`116.59` server + `4.68` stub) | `121.47` | `575.63` |
| After loading YuNet (`0.22 MiB`) | `46.11` | `111.29` (infer) | `512.44` |
| After loading AgeVision DINO ONNX (`1.22 GB`) | `1,245.36` | `1,261.02` (load) / `1,347.91` (8-face infer) | `1,705.84` / `1,819.98` |
| After loading GRA_Net Compact (`52.83 MiB`, TF `2.18.1`) | `478.82` | `535.47` | `1,418.30` |
| After loading Expression CNN (`4.88 MiB`, TF `2.18.1`) | `452.27` | `538.42` (8-face TTA-5) | `1,364.29` / `1,450.29` |
| **Combined AgeVision ONNX + Expression CNN (TF)** | **`1,652.21`** | **`1,785.74`** (8-face infer) | **`2,557.89`** / **`2,700.77`** |
| Combined 5 concurrent users (`multi_face.jpg` + TTA-5) | `1,889.49` | **`1,946.41`** | **`2,905.51`** (`2,963.94` peak) |
| `4000×3000` (`12 MP`) preprocessing alone (YuNet + prep + draw) | `758.85` (from `95.84`) | **`997.02`** (`+901.18 MB`) | — |
| `repeated_predictions` (`25` × 8-face ONNX + TTA-5) | `1,825.29 -> 1,842.39` | `1,868.03` | `2,770.15 -> 2,787.21` |
| `webrtc_camera` (`30` frames @ `1280×720`, ONNX) | `1,344.66` | `1,362.80` | `1,818.94` (`1,836.59` peak) |

---

## 4. Model Loading Behavior

Measured via [model_loading_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/model_loading_profiler.py) -> [model_loading_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/model_loading_profile.json):

- **Streamlit `@st.cache_resource` works as intended**: Cold misses under `3` concurrent threads executed the initializer **exactly once** (`invocations = 1`, `unique_returned_object_ids = 1`), and `AppTest` navigation across all pages did not reload models or raise exceptions.
- **Cold-load timings**: `yunet` `165.21 ms`, `haar` `164.41 ms`, `agevision_onnx` `2,266.95 ms`, `gra_net_compact` `6,294.12 ms` (or `23.17 s` when cold-importing TF in `memory_profiler`), `expression_v1` `6,588.80 ms`.
- **Duplicate session impact (`duplicate_onnx_x2`)**: Creating a second `InferenceSession` for `faceage_dino_fp32.onnx` doubles RSS from `1,235.62 MB` to **`2,410.52 MB`** (`2,891.71 MB` peak private). Never run `>1` server worker process in the same low-RAM container or co-locate Streamlit + FastAPI without external model serving.
- **FastAPI defect**: `inference/api_engine.py:143` calls `load_emotion_assets()` uncached on every request with `include_emotion=true`.

---

## 5. Concurrency Bottlenecks & Test Verification

Measured via [cpu_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/cpu_profiler.py) -> [cpu_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/cpu_profile.json) and `pytest deployment_optimization/tests` ([concurrency_tests.log](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/concurrency_tests.log)):

- **Latency scaling (`multi_face.jpg`, `8` faces, ONNX + Emotion TTA-5, `16`-core local host)**:
  - `1` user: `4,179.99 ms` wall (`16,640.62 ms` CPU, `3.98` cores, `1,801.94 MB` peak RSS)
  - `2` users: `7,296.03 ms` wall (`35,203.12 ms` CPU, `4.82` cores, `1,832.49 MB` peak RSS)
  - `3` users: `10,226.03 ms` wall (`57,968.75 ms` CPU, `5.67` cores, `1,874.47 MB` peak RSS)
  - `5` users: `16,372.99 ms` wall (`118,562.50 ms` CPU, `7.24` cores, `1,946.41 MB` peak RSS)
- **`_YUNET_LOCK` contention**: Bounded (`51.63–238.24 ms` max wait) on `1024×768` images, but scales to `~625 ms` per user on `12 MP` full-res images.
- **Automated suite result**: All **`17 / 17`** tests in `deployment_optimization/tests/` passed (`113.06 s`) for the Streamlit pipeline model (`_YUNET_LOCK` + cached `EmotionPredictor` + `AppTest` single-user uploads + live `streamlit run` 2/3-session WebSockets + SQLite 5-user concurrent scoping + SHA-256 verification).
- **Separate API crash probe**: Executing `inference.api_engine.analyze()` concurrently across 5 mixed-resolution threads failed with exit code **`0xc0000374`** (`3221226356`, Windows heap corruption / access violation at `inference/api_engine.py:68`), preserved in [api_engine_crash_probe.log](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/api_engine_crash_probe.log).

---

## 6. Session Isolation Findings

- **Isolated**: `st.session_state` per WebSocket session (`AppTest` + live `streamlit run`), Guest history in-memory only, and SQLite `prediction_history` / `emotion_prediction_history` / `user_consent` / `user_preferences` scoped strictly by `user_id`.
- **Broken**: `LiveInferenceProcessor.latest_instance` (`app.py:9025, 9057, 9303, 8470, 8488`) allows any session rendering a non-camera page to terminate another user's active Live Camera stream.

---

## 7. Streamlit Community Cloud Limitations

- Tight container memory (`~1 GB`–`2.7 GB` ceiling) vs. `1.65–1.79 GB` co-resident ONNX + TF baseline leaves little or no margin for multi-user `4–12 MP` uploads.
- `1–2` shared vCPUs turn `16.6–27.0 s` CPU requests into `30–60+ s` stalls under `2–3` concurrent users, triggering `_run_with_timeout` (`60 s`), thread abandonment, and health-check timeouts.
- Single-process architecture offers no process isolation or horizontal scaling; one OOM restarts the server for every connected user.
- Git LFS tracks `~2.34 GB` in `models/` (`1.22 GB` `faceage_dino_fp32.onnx` + `~1.12 GB` unused `.keras` files), slowing deploys and stressing storage limits; local SQLite `data/app.db` does not survive container rebuilds.

---

## 8. Classification of Findings

### Confirmed Problems
1. `1.25–1.79 GB` RSS (`1.71–2.70 GB` private) static + inference footprint from `faceage_dino_fp32.onnx` + TensorFlow co-residency.
2. `+901 MB` RSS preprocessing spike on `12 MP` (`4000×3000`) uploads from full-res YuNet + per-face full-frame `emotion/preprocessing.py` RGB->BGR conversion + `CV_64F` Laplacian + RGBA `alpha_composite`.
3. `0xc0000374` native heap corruption crash in `inference/api_engine.py:68` (unprotected `cv2.FaceDetectorYN`) + uncached `load_emotion_assets()` at `api_engine.py:143`.
4. Cross-session `LiveInferenceProcessor.latest_instance` termination bug (`app.py:8488, 9025`).
5. Unbounded concurrent ONNX/TF thread oversubscription (`4.18 s -> 16.37 s` across 1–5 users locally) and non-cancellable `_run_with_timeout` thread abandonment (`app.py:8926`).
6. Per-session `st.session_state` retention of full-res PIL images + double Snapshot decode (`app.py:11704, 11727`) + redundant rerun `draw_detections` & PNG encoding + `postScriptGC = false` (`.streamlit/config.toml:18`).
7. High WebRTC stream CPU usage (`4.03` cores for 1 `720p` stream).

### Potential Problems
1. SQLite `journal_mode=delete` lock contention (`OperationalError: database is locked`) during simultaneous registered-user saves.
2. Simultaneous PBKDF2 (`600,000` iterations) login CPU spikes on 1 vCPU hosts.
3. Git LFS quota/storage errors on Streamlit Community Cloud from `~2.34 GB` model history/files.
4. Thread accumulation if `LiveInferenceProcessor.close()` exits without joining worker threads across repeated stream restarts.

### Problems Not Reproduced / Ruled Out as Primary Cause
1. **Repeated model reloads on Streamlit reruns or concurrent cold misses**: Not reproduced — `@st.cache_resource` loaded once and reused cleanly across reruns and concurrent cold threads.
2. **Unbounded per-request memory leak during repeated predictions**: Not reproduced — Python `tracemalloc` remained bounded (`1.27 MB` post-GC across 25 multi-face iterations), and native RSS grew modestly (`+17.1 MB` over 25 runs) before plateauing.
3. **Emotion TTA-5 tensor batch size as primary OOM trigger**: Ruled out — `48×48×1` × 5 views adds only `~14.5 MB` process RSS for 8 faces; the real culprit in emotion preprocessing is full-frame RGB->BGR conversion per face.

---

## 9. Recommended Optimizations & Expected Improvements

*(Detailed design in [08_OPTIMIZATION_PROPOSAL.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/08_OPTIMIZATION_PROPOSAL.md).)*

1. **Immediate Correctness & Safety Fixes (P0)**:
   - Add `threading.Lock()` around `cv2.FaceDetectorYN` in `inference/api_engine.py:63-68` and cache `load_emotion_assets()` with `@lru_cache(maxsize=1)`.
   - Remove process-wide `LiveInferenceProcessor.latest_instance` termination (`app.py:8467-8491, 9025, 9057, 9303`) so cleanup only affects the active user's `st.session_state["age_gender_live_stream"]`.
   - Crop face ROIs **before** RGB->BGR conversion in `emotion/preprocessing.py` and `services/quality.py:face_quality()`.
2. **Memory & Preprocessing Optimization (P1)**:
   - Downscale YuNet input in `detect_group_faces()` (`app.py:6211-6228`) to a bounded max dimension (e.g., `1600–1920 px`), scaling boxes back to native resolution for full-res prediction crops.
   - Deduplicate `decode_image` in Snapshot (`app.py:11704, 11727`), stop storing full-res `image` / `annotated` / `cropped_faces` in `st.session_state` after rendering previews and pre-built PNG bytes, and avoid per-rerun `draw_detections` / PNG re-encoding.
   - Optimize `draw_live_camera_detections()` to avoid double full-frame RGBA allocations and cap WebRTC input resolution to `APP_CONFIG.camera_max_width × camera_max_height` (`640×480`).
3. **Concurrency, GC & Database Tuning (P1–P2)**:
   - Add a `threading.BoundedSemaphore` (`1`–`2` slots) around heavy inference + reusable bounded worker pool (avoiding orphaned `_run_with_timeout` threads), and tune ORT/TF intra-op thread counts (`1`–`2` per request on cloud vCPUs).
   - Enable `postScriptGC = true` in `.streamlit/config.toml` (while preserving Keras session protection) and SQLite `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`.
4. **Deployment Sizing / Hosting Topology (P3)**:
   - Recognize that `faceage_dino_fp32.onnx` (`1.22 GB`) + `TensorFlow` (`+405 MB` RSS) requires **`≥ 4 GB` container RAM** for reliable multi-user production hosting (or split heavy ONNX/TF inference into an API backend / select `gra_net_compact` on `1 GB`-class Streamlit Cloud tiers).

---

## 10. Risks & Rollback Strategy

| Proposed Change | Key Risk | Mitigation & Verification | Rollback Strategy |
|---|---|---|---|
| Downscaling YuNet detection input (`detect_group_faces`) | Potential drop in recall for very small background faces in ultra-high-res group photos | Validate F1/recall on `experiments/evaluation/group_eval` and `test_fixtures/multi_face.jpg` before merging; keep `1600`/`1920 px` threshold configurable via env var | Revert `detect_group_faces` scaling helper to pass native resolution |
| Crop-first refactor in `emotion/preprocessing.py` & `services/quality.py` | Off-by-one clamping if `bbox` extends outside image bounds | Assert bitwise array equality (`np.array_equal`) vs original `preprocess_face` across edge/out-of-bounds boxes + pass `tests/test_ml_pipeline.py` | Revert single function change in `emotion/preprocessing.py` / `services/quality.py` |
| Inference `BoundedSemaphore` (`1–2` slots) | Queued wait time increases slightly for 3rd/4th simultaneous user instead of failing | Set fair timeout check *before* entering semaphore so abandoned requests never consume inference slots | Remove semaphore wrapper or bump slot env var |
| Re-enabling `postScriptGC = true` | `gc.collect(2)` pause (~10–50 ms) after Live Camera fragments | Benchmark Live Camera 0.5 s fragment cadence; alternatively trigger `gc.collect()` only after heavy upload inference rather than every fragment | Toggle `postScriptGC = false` in `.streamlit/config.toml` |
| Removing `LiveInferenceProcessor.latest_instance` | Relies on `streamlit-webrtc` `ctx._get_worker().stop()` + `on_ended()` cleanup | Test WebRTC start -> page switch -> restart in live browser / Playwright | Restore per-session cleanup + weakref registry keyed by `session_id` |

**Overall Rollback Guarantee**: All protected model weights (`agevision_onnx`, `gra_net_compact`, `expression_v1`, `yunet`), architectures, preprocessing math contracts, thresholds, DB schemas, auth logic, and API contracts remained unmodified (100% SHA-256 verified). Detailed per-file changes and revert procedures are documented in [11_IMPLEMENTATION_REPORT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/11_IMPLEMENTATION_REPORT.md).

---

## 11. P0–P3 Implementation Results Summary

Full implementation details and side-by-side metrics live in [11_IMPLEMENTATION_REPORT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/11_IMPLEMENTATION_REPORT.md). Verified outcomes after all final code changes (`92 / 92` pytest tests passing cleanly):

| Optimization Area | Pre-Implementation Baseline | Post-Optimization Observed | Status |
|---|---|---|---|
| FastAPI YuNet concurrency (`5` threads, alternating dims + emotion) | `0xc0000374` native heap corruption crash + uncached Keras reload | `0` crashes (`4/4` API tests pass; shared `_YUNET_LOCK` + cached emotion assets) | **Resolved (P0)** |
| Cross-session Live Camera (`LiveInferenceProcessor.latest_instance`) | Navigating user killed another session's camera stream | Session-scoped `st.session_state` worker/processor cleanup only; User A unaffected | **Resolved (P0)** |
| `12 MP` (`4000×3000`, `80` faces) preprocessing spike | `997.02 MB` peak RSS (`+901.18 MB`), `624.69 ms` YuNet, `471.69 ms` emo prep | `336.84 MB` peak RSS (`-66.2%`), `168.50 ms` YuNet (`-73.0%`), `6.64 ms` emo prep (**71× faster**) | **Resolved (P1)** |
| Multi-user peak RAM (`5` concurrent `multi_face.jpg` + TTA-5) | `1,946.41 MB` peak RSS (`2,963.94 MB` peak private), `7.24` cores unthrottled | `1,826.46 MB` peak RSS (`-119.95 MB`), `2,789.59 MB` peak private (`-174.35 MB`), `4.34` cores, `38.18 s` wall (`5/5` passed) | **Resolved (P1/P3)** |
| Rerun retention & PNG/decode duplication | Retained full-res PIL `image` / `annotated` / `cropped_faces`, double Snapshot decode, `postScriptGC = false`, `journal_mode=delete` | Single-decode Snapshot (`analyze_decoded_image`), pre-built preview/crops/PNG/exports, `postScriptGC = true`, SQLite `WAL` (`busy_timeout=5000`) | **Resolved (P2)** |
| Local `1`-vCPU constrained simulation (`3` concurrent uploads incl. `12 MP`) | Not tested / risked thread saturation & `60 s` starvation | `3/3` completed (`faces = 8, 8, 1`), `69.83 s` total, `1,866.39 MB` peak RSS (note: Windows local test does not prove Streamlit Cloud stability) | **Verified Locally (P3)** |
| Protected model files & Git LFS inventory | `2.47 GB` (`15` LFS objects) in `models/` | All 4 registry models SHA-256 matched (`100%`); `11` non-registry `.keras` checkpoints (`~1.19 GB`) audited and preserved | **Verified (P3)** |
