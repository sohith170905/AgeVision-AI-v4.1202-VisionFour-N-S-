# 11. Implementation Report — AgeVision AI P0–P3 Deployment Optimizations

**Project**: AgeVision AI (`https://github.com/sohith170905/Age-and-Gender-AI`, branch `realworld-upgrade`)
**Reference Documents**: [10_FINAL_AUDIT_REPORT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/10_FINAL_AUDIT_REPORT.md) | [08_OPTIMIZATION_PROPOSAL.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/08_OPTIMIZATION_PROPOSAL.md)
**Test Environment**: Windows (`Python 3.11.9`, `16` logical CPUs, `16 GiB` host RAM; plus isolated `1`-vCPU affinity subprocess tests). *All protected model weights, architectures, training pipelines, thresholds, TTA logic, auth behavior, DB schemas, UI design, and API contracts remain unchanged.*

---

## 1. Modified Files Inventory

Only the targeted application modules required by P0–P3 (plus profiling/test additions in [deployment_optimization/](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization)) were edited by this optimization pass:

| Phase | File | Summary of Changes |
|---|---|---|
| **P0, P1, P2, P3** | [inference/api_engine.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/inference/api_engine.py) | Added `_YUNET_LOCK`, `_ENGINE_LOAD_LOCK`, `_DETECTOR_LOAD_LOCK`, `_EMOTION_LOAD_LOCK`, cached `load_cached_emotion_assets()`, clean `RuntimeError` wrappers for `503 model_unavailable`, safe `MAX_DETECT_DIMENSION = 1600` YuNet scaling, `inference_slot(timeout_s=60.0)` gating, and `get_cpu_thread_budget()` + `configure_tf_threads()`. |
| **P0, P1, P2, P3** | [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py) | Removed cross-session `LiveInferenceProcessor.latest_instance` / `stop_latest()`, scoped `_stop_live_webrtc_worker()` and `_age_gender_live_stream_session_processor` strictly to `st.session_state`, moved UI error calls out of `@st.cache_resource load_model()`, hardened model init/inference `try...except` paths, added `MAX_DETECT_DIMENSION = 1600` in `detect_group_faces()`, converted `_run_with_timeout()` to daemon threads without per-call `ThreadPoolExecutor` leaks, gated inference with `inference_slot()` (non-blocking yield in Live Camera `_attr_loop`), added `analyze_decoded_image()` to eliminate Snapshot double-decode, pre-built Single/Group preview/crop/PNG/export bundles while dropping full-res PIL images from `st.session_state`, downscaled Emotion preview cache + removed duplicate JS bridge, enabled SQLite `WAL` (`busy_timeout=5000`), and deferred heavy model loading until after face detection succeeds. |
| **P1** | [emotion/preprocessing.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/preprocessing.py) | Cropped `(x1, y1, x2, y2)` from source image/array **before** `RGB->BGR` and `BGR->GRAY` conversion (eliminating full-frame copies per face in multi-face loops while preserving bitwise identical outputs). |
| **P1** | [emotion/predictor.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/predictor.py) | Avoided redundant full-frame `image.convert("RGB")` copy when input `mode == "RGB"`. |
| **P3** | [emotion/model_loader.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/model_loader.py) | Applied shared `configure_tf_threads(tf)` prior to loading AG-44B (`emotion_model.keras`). |
| **P1** | [services/quality.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/services/quality.py) | Cropped `(x1, y1, x2, y2)` prior to `np.asarray` in `face_quality()`, eliminated redundant full-res `.convert("RGB")` copy in `image_quality()`, and used `cv2.meanStdDev(cv2.Laplacian(...))` to avoid temporary `CV_64F` `.var()` arrays. |
| **P1, P3** | [services/analysis.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/services/analysis.py) | Added `get_cpu_thread_budget()`, `configure_tf_threads()`, `get_inference_semaphore()` (`AGEVISION_MAX_CONCURRENT_INFERENCE`, default `2`, clamped `[1, 4]`), and `inference_slot(timeout_s=...)`. |
| **P1** | [ui/face_select.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/ui/face_select.py) | Cropped `(x1, y1, x2, y2)` before `RGB` conversion in `generate_face_crop()`; avoided redundant `.convert("RGB")` copy in `annotate_faces_image()`. |
| **P1** | [ui/live_camera_ui.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/ui/live_camera_ui.py) | Drew translucent pills and HUD directly onto `ImageDraw.Draw(output, "RGBA")` instead of allocating a second full-frame RGBA overlay + `Image.alpha_composite()`. |
| **P2** | [.streamlit/config.toml](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/.streamlit/config.toml) | Changed `postScriptGC` from `false` to `true` (paired safely with `app.py`'s `_agevision_clean_problem_modules` guard). |

*(Note: Pre-existing working-tree modifications in `api/main.py` and `services/tracking.py` from earlier repository work were left untouched.)*

### Test & Profiling Additions in `deployment_optimization/`
- New test suites: [test_fastapi_concurrency.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_fastapi_concurrency.py), [test_live_camera_isolation.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_live_camera_isolation.py), [test_image_preprocessing_regression.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_image_preprocessing_regression.py), [test_prediction_consistency.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_prediction_consistency.py).
- Updated multi-user/regression tests: [test_session_isolation.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_session_isolation.py), [test_two_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_two_users.py), [test_three_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_three_users.py), [test_five_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_five_users.py).
- Updated profilers (`memory_profiler.py`, `cpu_profiler.py`) to call the live production helpers (`api_engine.detect`, `inference_slot`, `get_cpu_thread_budget`), with untouched baseline logs archived as `pre_impl_*.json` / `.log`.

---

## 2. Exact Technical Changes by Phase

### Phase 1 — P0 Critical Fixes
1. **FastAPI YuNet Race (`0xc0000374`) & Uncached Emotion Reload ([inference/api_engine.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/inference/api_engine.py))**:
   - Protected `detector.setInputSize()` + `detector.detect(bgr)` inside `with _YUNET_LOCK:`.
   - Wrapped `_load_engine_cached()`, `_load_detector_cached()`, and new `_load_emotion_assets_cached()` inside dedicated threading locks (`_ENGINE_LOAD_LOCK`, `_DETECTOR_LOAD_LOCK`, `_EMOTION_LOAD_LOCK`) so simultaneous cold misses never duplicate `1.22 GB` ORT sessions or reload `emotion_model.keras` on every request.
2. **Cross-Session Live Camera Isolation ([app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py))**:
   - Removed the shared class attribute `LiveInferenceProcessor.latest_instance` and `stop_latest()`.
   - Scoped `_stop_live_webrtc_worker(key)` strictly to the calling session's `st.session_state["age_gender_live_stream"]` and `st.session_state["_age_gender_live_stream_session_processor"]`.
   - Updated `LiveInferenceProcessor.close()` to clear frame/tracker buffers and join `_detect_thread` / `_attr_thread` (`timeout=0.35`).
3. **Safe Initialization & Inference Error Handling**:
   - Removed `st.error(...)` from inside `@st.cache_resource def load_model()`, displaying the UI error instead in `predict_face(..., show_errors=True)`.
   - Wrapped `load_clientscan_model()` (`app.py`, `api_engine.py`), `_run_staged_analysis_pipeline()` model pre-load, Snapshot `load_clientscan_model()` / `load_model()`, and `LiveInferenceProcessor._detect_loop` / `_attr_loop` init errors cleanly so missing or corrupted model files return controlled errors (`503 model_unavailable` in FastAPI; clean UI error banners / status in Streamlit) rather than uncaught tracebacks or per-frame log floods.

### Phase 2 — P1 Memory and Concurrency
1. **Crop-First Emotion & Quality Preprocessing**:
   - [emotion/preprocessing.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/preprocessing.py): `preprocess_face()` clamps `(x1, y1, x2, y2)` and crops the ROI *before* `RGB->BGR` and `BGR->GRAY`, avoiding `N × 36 MB` full-frame copies on `12 MP` uploads.
   - [services/quality.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/services/quality.py): `face_quality()` crops `(x1, y1, x2, y2)` first; `image_quality()` avoids redundant `RGB` copies and uses `cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_64F))`.
   - [ui/face_select.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/ui/face_select.py) & [ui/live_camera_ui.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/ui/live_camera_ui.py): `generate_face_crop()` crops before converting; `draw_live_camera_detections()` uses direct `ImageDraw.Draw(output, "RGBA")` instead of full-frame RGBA `alpha_composite`, and `LiveInferenceProcessor.recv()` avoids redundant `rgb.copy()`.
2. **Safe Detection Resolution Scaling (`MAX_DETECT_DIMENSION = 1600`)**:
   - Added `1600 px` BILINEAR downscaling before YuNet in both `app.py:detect_group_faces()` and `inference/api_engine.py:detect()` (matching existing Haar `detect_faces()` policy at `app.py:6315`), scaling boxes and landmarks back to native coordinates so **all prediction crops remain full-resolution**. Images `<= 1600 px` remain 100% untouched.
3. **Bounded Concurrency & Thread Lifecycle**:
   - Replaced per-call `ThreadPoolExecutor` creation in `app.py:_run_with_timeout()` with daemon threads (`threading.Thread(..., daemon=True)`).
   - Added process-wide `inference_slot(timeout_s=...)` (`BoundedSemaphore`, default `2` concurrent heavy inferences via `AGEVISION_MAX_CONCURRENT_INFERENCE`) across `app.py` (Single, Group, Snapshot, Emotion) and `inference/api_engine.py:analyze()`, while `LiveInferenceProcessor._attr_loop` uses non-blocking `acquire(blocking=False)` so background camera frames yield CPU during concurrent uploads.

### Phase 3 — P2 Application Optimization
1. **GC Configuration ([.streamlit/config.toml](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/.streamlit/config.toml))**: Enabled `postScriptGC = true` while preserving `_agevision_clean_problem_modules()` so orphaned PIL/NumPy buffers reclaim promptly without resetting Keras state.
2. **Duplicate Snapshot Decode Eliminated ([app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py))**: Added `analyze_decoded_image(image, backend)` and switched Snapshot mode from `analyze_uploaded_image(image_bytes, ...)` to `analyze_decoded_image(image, ...)` so snapshots decode once. Added Snapshot URI caching (`live_snapshot_annotated_uri`, `live_snapshot_orig_uri`, `live_snapshot_crop_uris`).
3. **Pre-Rendered Bundles & Zero Full-Res `st.session_state` Retention ([app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py))**: `_run_staged_analysis_pipeline()` computes `draw_detections` once, builds display-sized previews (`<=340×230` Single / `<=850×600` Group), resized crop thumbnails/JPEG URIs, `annotated_png` bytes (`compress_level=3`), and `export_csv`/`json`/`pdf` bytes once, dropping full-res `image`, `annotated`, and unresized `cropped_faces` before storing the bundle. Expression Analysis downscales `preview_image` (`<= 1200 px`), pops `raw_bytes` after history save, and removes the duplicate camera coordinator bridge call.
4. **SQLite Concurrent Write Tuning ([app.py:get_database_engine](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py#L7414-L7430))**: Added `timeout=30` and SQLAlchemy `connect` listener running `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, `PRAGMA busy_timeout=5000;`.

### Phase 4 — P3 Deployment Tuning
1. **Adaptive ORT/TF Thread Cap (`get_cpu_thread_budget()`)**: Bounded ORT/TF intra-op parallelism to `max(1, min(4, cpu_count))` (`inter_op=1`, configurable via `AGEVISION_CPU_THREADS`).
   - *Important engineering finding*: Adding `session.intra_op.allow_spinning="0"` in ONNX Runtime was tested and **reverted** because Windows thread sleep/wakeup barriers caused severe contention regressions under concurrent TF+ORT load (`193.75 s` with 1 `TimeoutError` in `onnx_emo_multi_5u` vs `38.18 s` `5/5` passed without `allow_spinning="0"`).
2. **Deferred Model Init Order ([app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py))**: In `_run_staged_analysis_pipeline()` and Emotion Analysis, heavy age/gender/emotion models now load **only after** lightweight YuNet confirms `>= 1` valid face (and single-face check passes), saving memory and latency on invalid/no-face uploads.
3. **Git LFS Model Inventory (Read-Only Audit — Zero Files Deleted)**:
   `models/` contains `15` Git LFS binaries (`~2.47 GB` on disk). Only **4 files (`~1.28 GB`)** are active in [config/model_registry.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/config/model_registry.json) (`faceage_dino_fp32.onnx`, `gra_net_age_tuned.keras`, `emotion/emotion_model.keras`, `face_detection_yunet_2023mar.onnx`). The other **11 `.keras` checkpoints (`~1.19 GB`)** are NOT referenced by `app.py`, `api/`, `inference/`, `emotion/`, `services/`, `core/`, `ui/`, or `tests/` (`paper_smoke*.keras`, `paper_fast*.keras`, `gra_net_paper_utkface.keras`, `gra_net.keras`, `gra_net_v2.keras`, `gra_net_age_balanced.keras`, `gra_net_age_focus_candidate.keras`, `gra_net_age_robust.keras`, `research_mobilenet_age.keras` — referenced only by local training/eval CLI scripts). All checkpoints were left intact per protection rules.

---

## 3. Before-and-After Measurements

### A. Memory Measurements ([pre_impl_memory_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/pre_impl_memory_profile.json) vs [memory_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/memory_profile.json))

| Scenario | Before RSS / Peak (MB) | After RSS / Peak (MB) | Change |
|---|---:|---:|---|
| **`12 MP` (`4000×3000`, `80` faces) preprocessing** | `758.85` / **`997.02`** (`tracemalloc 229.03`) | `248.60` / **`336.84`** (`tracemalloc 137.41`) | **`-660.18 MB` peak RSS (`-66.2%`)**, **`-40.0%` Python heap** |
| **Combined AgeVision ONNX + Emotion (`8`-face infer)** | `1,777.54` / `1,785.74` (`2,700.77` priv) | `1,766.45` / `1,769.02` (`2,686.15` priv) | `-16.72 MB` peak RSS, `-14.62 MB` peak private |
| **`repeated_predictions` (`25` × 8-face + `30`× GRA_Net)** | `1,842.39` / `1,868.03` (`2,807.66` priv end) | `1,825.11` / `1,850.75` (`2,751.37` priv end) | `-17.28 MB` peak RSS, **`-56.29 MB` private** |
| **`onnx_multi_5u` (`5` concurrent users, `8` faces)** | `1,447.31` / `1,500.73` (`2,078.98` priv) | `1,369.61` / `1,405.92` (`1,919.82` priv) | **`-94.81 MB` peak RSS**, **`-159.16 MB` private** |
| **`onnx_emo_multi_5u` (`5` concurrent users + TTA-5)** | `1,889.49` / **`1,946.41`** (`2,963.94` priv) | `1,799.09` / **`1,826.46`** (`2,789.59` priv) | **`-119.95 MB` peak RSS**, **`-174.35 MB` private** |
| **`granet_multi_3u` (`3` concurrent users, GRA_Net)** | `581.64` / `609.03` (`1,546.61` priv) | `559.50` / `580.60` (`1,516.83` priv) | **`-28.43 MB` peak RSS**, `-29.78 MB` private |
| **`webrtc_camera` (`30` frames @ `1280×720`)** | `1,344.66` / `1,362.80` (`1,836.59` priv) | `1,344.62` / `1,352.56` (`1,825.80` priv) | `-10.24 MB` peak RSS, `-10.79 MB` peak private |

### B. CPU & Latency Measurements ([pre_impl_cpu_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/pre_impl_cpu_profile.json) vs [cpu_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/cpu_profile.json))

| Benchmark | Before Wall / Cores | After Wall / Cores | Notes |
|---|---:|---:|---|
| `12 MP` YuNet detect + `10`-face emotion prep | `624.69 ms` YuNet + `471.69 ms` emo prep | **`168.50 ms` YuNet (`-73.0%`) + `6.64 ms` emo prep (`-98.6%`)** | **`71×` speedup on emotion prep** via crop-first preprocessing |
| `onnx_multi_2u` (`2u`, `8` faces) | `11,548 ms` / `4.99` cores | `12,405 ms` / `4.99` cores | Comparable latency; `2/2` pass, lower peak commit |
| `onnx_multi_3u` (`3u`, `8` faces) | `11,906 ms` / `5.91` cores | `20,374 ms` / `4.63` cores | Controlled queue (`slot=2`) caps concurrent cores |
| `onnx_multi_5u` (`5u`, `8` faces) | `13,613 ms` / `8.01` cores (`50.0%`) | `32,923 ms` / `4.77` cores (`29.8%`) | **`-40.4%` peak core demand**, `5/5` completed `< 60 s` |
| `onnx_emo_multi_2u` (`2u`, `8` faces + TTA-5) | `7,296 ms` / `4.82` cores | `14,831 ms` / `4.48` cores | Includes semaphore + live production path overhead (`2/2` pass) |
| `onnx_emo_multi_3u` (`3u`, `8` faces + TTA-5) | `10,226 ms` / `5.67` cores | `24,685 ms` / `4.18` cores | Bounded concurrency (`3/3` completed, `< 25 s`) |
| `onnx_emo_multi_5u` (`5u`, `8` faces + TTA-5) | `16,373 ms` / `7.24` cores (`45.3%`) | `38,176 ms` / `4.34` cores (`27.1%`) | **`-40.1%` peak core demand**, **`5/5` completed `< 38.2 s`** |
| `granet_multi_3u` (`3u`, GRA_Net) | `907 ms` / `4.12` cores | `2,600 ms` / `2.24` cores | **`-45.6%` peak core demand**, `3/3` completed |

---

## 4. Prediction Consistency & Asset Integrity Results

- **Emotion Preprocessing Bitwise Equality** ([test_image_preprocessing_regression.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_image_preprocessing_regression.py)): Verified `np.testing.assert_array_equal` across RGB, RGBA, L (grayscale), and NumPy ndarray inputs including boundary-clamped boxes (`0` pixel delta).
- **Quality Metric Equivalence**: Verified `image_quality()` luminance matching to `1e-12` and Laplacian blur variance to `1e-9` plus identical `face_quality()` flags.
- **12 MP Scaled vs Native Detection Consistency** ([test_prediction_consistency.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_prediction_consistency.py)): On `4000×3000` (`multi_face.jpg` upscaled), `MAX_DETECT_DIMENSION = 1600` matched native `4000×3000` YuNet (`8 / 8` faces detected, `IoU >= 0.60`, `8/8` gender match, age diff `0–2` years across all 8 faces, identical top emotion labels).
- **Protected Model Assets SHA-256 Check**:
  - `agevision_onnx` (`models/faceage_dino_fp32.onnx`): `B0FEFB4473978DAE8128803D4577DE2586F974198991F2C6252A5609DFFB3233` — **MATCH**
  - `gra_net_compact` (`models/gra_net_age_tuned.keras`): `4F6ECCDDB4A58D81620472714D80D7056271641A47B862DBBEAA9E57E54BF7E0` — **MATCH**
  - `expression_v1` (`models/emotion/emotion_model.keras`): `D1EF71D7A88D3C010ACAEBB175A8EA88EF04A9250BFDEE0908FE47D6ED58FE0B` — **MATCH**
  - `yunet` (`models/face_detection_yunet_2023mar.onnx`): `8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4` — **MATCH**

---

## 5. Verification Test Results (Post-Final Edit)

Command executed after final code edit (`.\venv\Scripts\python.exe -m pytest tests deployment_optimization/tests -v` -> [post_impl_full_tests.log](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/post_impl_full_tests.log)):
- **Result**: **`92 passed, 0 failed, 0 skipped` in `521.08 s` (`0:08:41`)**.
- Coverage across all 10 required optimization suites + existing 62 baseline tests:
  1. Existing app/API/ML/UI tests (`tests/`): **62/62 passed** (including `.npz` synthetic regression baselines, auth/legacy claims, UI navigation, exports).
  2. Single-user (`test_single_user.py`): **3/3 passed** (Single Person UI, Group + Emotion UI, direct pipeline).
  3. Two-user (`test_two_users.py`): **3/3 passed** (concurrent ONNX + Emotion, live `streamlit run` 2-WS server, concurrent `12 MP` uploads + SQLite `WAL` writes).
  4. Three-user (`test_three_users.py`): **3/3 passed** (concurrent 3-user ONNX + Emotion, live `streamlit run` 3-WS server, **constrained `1`-vCPU `SetProcessAffinityMask(1)` simulation**: `3/3` uploads incl. `12 MP` passed in `69.83 s`, peak RSS `1,866.39 MB`, peak private `1,824.61 MB`, saved in [constrained_1vcpu_result.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/constrained_1vcpu_result.json)).
  5. Five-user & stability (`test_five_users.py`): **2/2 passed** (5 concurrent users, 3 users × 5 repeated multi-face predictions).
  6. Session isolation (`test_session_isolation.py`): **3/3 passed** (`AppTest` isolation, 5-user SQLite writes, `latest_instance` removal verification).
  7. Model loading (`test_model_loading.py`): **5/5 passed** (SHA-256 hashes, 5-thread API cache reuse, 3-thread cold `@st.cache_resource` miss, `AppTest` navigation stability, TTA-5 contract).
  8. Image preprocessing & concurrency gate (`test_image_preprocessing_regression.py`): **4/4 passed** (bitwise emotion crop equality, quality metric parity, `12 MP` RSS delta `< 350 MB`, semaphore cap `<= 2` & timeout test).
  9. FastAPI concurrency (`test_fastapi_concurrency.py`): **4/4 passed** (5-thread alternating-size `analyze(include_emotion=True)` without crash, cached emotion model reuse, concurrent HTTP `POST /api/v1/analyze`, missing-weight `RuntimeError -> 503`).
  10. Live Camera isolation (`test_live_camera_isolation.py`): **1/1 passed** (User B leaving Live Camera to Home closes only User B's worker while User A's stream stays running).
  11. Prediction consistency (`test_prediction_consistency.py`): **2/2 passed** (deterministic single/multi predictions + `12 MP` scaled vs native parity).

---

## 6. Remaining Limitations & Honesty Notice

1. **Streamlit Community Cloud Stability Not Proven by Windows Tests**: All tests ran on Windows (`16` host cores, `16 GiB` RAM, plus `1`-vCPU affinity simulation). Actual Linux container cgroup limits on Streamlit Community Cloud (`~1–2.7 GB` hard RAM ceiling) can only be confirmed via live deployment smoke testing.
2. **Co-Resident Static RAM Floor (`~1.65–1.83 GB` RSS)**: Even with all image/cache spikes eliminated, loading `faceage_dino_fp32.onnx` (`1.22 GB`) + `TensorFlow` + `emotion_model.keras` in a single Python process requires **`~1.79–1.83 GB` RSS** (`~2.55–2.79 GB` private commit on Windows). On `1 GB` cloud containers, `AgeVision ONNX + TensorFlow` will still OOM unless hosted on a **`>= 4 GB` RAM container**, routed to an external FastAPI inference service, or run with `AGE_GENDER_MODEL=gra_net_compact` (`~477–580 MB` RSS).
3. **`1`-vCPU `12 MP` Queue Latency (`69.83 s` in Constrained Sim)**: With `AGEVISION_CPU_THREADS=1`, `AGEVISION_MAX_CONCURRENT_INFERENCE=1`, running `3` heavy multi-face requests back-to-back (including an `8`-face `12 MP` photo) took `69.83 s` total (`69.82 s` worst-case queued wait on the 3rd request, which exceeds the `60.0 s` UI stage deadline if all `3` users click simultaneously on `1` vCPU — the 3rd user receives a clean Retry message instead of crashing the server).
4. **Ephemeral SQLite & Git LFS Storage**: Container-local `data/app.db` (`WAL`) resets on Streamlit Cloud rebuilds (use PostgreSQL via `DATABASE_URL` for durable production persistence). Unreferenced Git LFS `.keras` files (`~1.19 GB` across 11 checkpoints) remain in the repo until manually pruned with `git rm` / LFS cleanup.

---

## 7. Deployment Instructions (Streamlit Cloud / Container)

1. **Recommended Hosting Tier**: Deploy on **>= 4 GB RAM, >= 2 vCPU** if keeping default `agevision_onnx` + Expression CNN (`gra_net_compact` runs cleanly under `1–2 GB` RAM).
2. **Environment Configuration** (optional overrides):
   - `AGEVISION_MAX_CONCURRENT_INFERENCE=2` (set to `1` on `1` vCPU / `<= 2.7 GB` containers to strictly prevent simultaneous inference overlap; `2` on `>= 2` vCPU / `>= 4 GB` containers).
   - `AGEVISION_CPU_THREADS=2` on `2` vCPU containers (`1` on `1` vCPU, defaults to `min(4, cpu_count)` automatically).
   - `DATABASE_URL` pointing to external PostgreSQL if persistent history across rebuilds is needed (otherwise SQLite auto-configures `WAL` + `5s` busy timeout).
3. **Optional Git LFS Pruning**: After verifying no external training scripts depend on them in deployment clones, removing unused experimental `.keras` checkpoints in `models/` (`paper_smoke*.keras`, `paper_fast*.keras`, `gra_net_paper_utkface.keras`, `research_mobilenet_age.keras`, etc.) reclaims `~1.19 GB` of container clone storage without touching production assets.

---

## 8. Rollback Instructions

Every phase cleanly reverts independently without altering model files or database schemas:

1. **Runtime Environment Rollback (Instant, Zero Code Change)**:
   - Set `AGEVISION_MAX_CONCURRENT_INFERENCE=4` to relax semaphore serialization.
   - Set `AGEVISION_CPU_THREADS=4` to force 4 intra-op threads cleanly.
2. **Code-Level Rollback**:
   - Revert individual files using standard Git (`git checkout HEAD -- <file>` or `git revert <commit>`):
     - GC setting: restore `postScriptGC = false` in [.streamlit/config.toml](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/.streamlit/config.toml).
     - API locking / caching: revert [inference/api_engine.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/inference/api_engine.py).
     - Preprocessing/Quality: revert [emotion/preprocessing.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/preprocessing.py), [emotion/predictor.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/emotion/predictor.py), [services/quality.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/services/quality.py), [ui/face_select.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/ui/face_select.py), [ui/live_camera_ui.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/ui/live_camera_ui.py).
     - Streamlit orchestration & concurrency helpers: revert [services/analysis.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/services/analysis.py) and [app.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/app.py).
3. **Protected Asset Verification After Rollback**:
   - Run `.\venv\Scripts\python.exe -m pytest tests/test_ml_pipeline.py -k "registry_paths_and_hashes or baseline_regression"` and `.\venv\Scripts\python.exe -m pytest deployment_optimization/tests/test_model_loading.py -v` to re-verify SHA-256 checksums and synthetic numerical baselines.
