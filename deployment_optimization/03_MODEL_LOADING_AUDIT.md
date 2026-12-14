# 03. Model Loading Audit

This audit traces every model and detector initialization path across the Streamlit UI, `emotion/`, `inference/`, and `face_detector.py`, backed by isolated measurements in [model_loading_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/model_loading_profile.json).

---

## 1. Inventory of Model Loaders & Caching Mechanisms

| Asset | File & Size | Streamlit Loader (`app.py`) | Cache Mechanism | FastAPI Loader (`inference/api_engine.py`) | Cache Mechanism |
|---|---|---|---|---|---|
| **AgeVision DINO ONNX** | `models/faceage_dino_fp32.onnx` (`1,162.68 MiB` / `1.22 GB`) | `load_clientscan_model()` (`app.py:6143-6169`) | `@st.cache_resource` | `load_engine("agevision_onnx")` (`api_engine.py:29-51`) | `@lru_cache(maxsize=2)` |
| **GRA_Net Compact (TF)** | `models/gra_net_age_tuned.keras` (`52.83 MiB`) | `load_model()` (`app.py:6111-6139`) | `@st.cache_resource` | `load_engine("gra_net_compact")` (`api_engine.py:29-51`) | `@lru_cache(maxsize=2)` |
| **Expression CNN (TF)** | `models/emotion/emotion_model.keras` (`4.88 MiB`) | `cached_emotion_predictor()` (`app.py:8188-8191`) | `@st.cache_resource` | `load_emotion_assets()` (`api_engine.py:143`) | **NONE (Uncached!)** |
| **YuNet Face Detector** | `models/face_detection_yunet_2023mar.onnx` (`0.22 MiB`) | `load_group_face_detector()` (`app.py:6198-6208`) | `@st.cache_resource` | `load_detector()` (`api_engine.py:54-60`) | `@lru_cache(maxsize=1)` |
| **Haar Cascade (app)** | OpenCV `haarcascade_frontalface_default.xml` (`0.89 MiB`) | `load_face_detector()` (`app.py:6178-6190`) | `@st.cache_resource` | Fallback to `face_detector.py` (`_detector` global) | Module global |

---

## 2. Measured Cold-Start Load Latency & RAM Impact

Measured in isolated subprocesses by [model_loading_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/model_loading_profiler.py):

| Model / Target | Disk Size (MiB) | Load Time (ms) | Before RSS (MB) | After RSS (MB) | Peak RSS (MB) | Delta RSS (MB) | Delta Private (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yunet` | `0.22` | `165.21` | `24.09` | `44.79` | `44.79` | `+20.70` | `+495.30` |
| `haar` | `0.89` | `164.41` | `24.09` | `44.11` | `44.11` | `+20.02` | `+495.93` |
| `agevision_onnx` | `1,162.68` | `2,266.95` | `24.13` | `1,235.92` | `1,251.60` | **`+1,211.79`** | **`+1,683.20`** |
| `gra_net_compact` | `52.83` | `6,294.12` | `24.14` | `477.32` | `533.50` | `+453.18` | `+1,401.53` |
| `expression_v1` | `4.88` | `6,588.80` | `24.14` | `449.09` | `449.09` | `+424.95` | `+1,346.66` |
| `duplicate_onnx_x2` (2 sessions) | `1,162.68` | `5,810.37` (both) | `24.09` | `2,410.52` | `2,426.35` | **`+2,386.43`** | **`+2,875.91`** |

---

## 3. Audit Questions & Empirical Findings

### 3.1 Do models load repeatedly during Streamlit reruns?
- **No, inside a single healthy Streamlit server process.** All 5 Streamlit loaders in `app.py` (`load_model`, `load_clientscan_model`, `load_face_detector`, `load_group_face_detector`, `cached_emotion_predictor`) use `@st.cache_resource`, and `AppTest` navigation across all pages ran cleanly without reloading models.
- **Confirmed Bug in FastAPI (`inference/api_engine.py:139-145`)**: In `analyze(..., include_emotion=True)`, `load_emotion_assets()` is called directly on **every API request** without `@lru_cache`. Every call re-reads and hashes `emotion_model.keras`, runs `tf.keras.models.load_model()`, executes a warmup forward pass, and allocates a fresh `EmotionPredictor` + `_model_lock`.

### 3.2 Do multiple copies of the same model exist?
- **Within Streamlit `app.py`**: No duplicate copies of `agevision_onnx` or `emotion_model.keras` exist when `@st.cache_resource` is hit (`concurrent_cache_resource_probe` confirmed `invocations_on_3_simultaneous_cold_misses == 1` and `unique_returned_object_ids == 1`).
- **Confirmed Multi-Process / Hybrid Risk**:
  - If Streamlit (`app.py`) and FastAPI (`api/main.py`) run in the same host/container without an external model server, each process creates its own `InferenceSession` (`faceage_dino_fp32.onnx`), doubling RAM to **`2,410.52 MB` RSS / `2,875.91 MB` private** (`duplicate_onnx_x2`).
  - Similarly, if a deployment supervisor (e.g., Gunicorn/Uvicorn workers > 1, or Streamlit server restart overlap) runs > 1 Python worker, the `1.22 GB` ONNX model is duplicated per process.
  - Inside `app.py`, **both** `agevision_onnx` (ONNX Runtime) and `expression_v1` (TensorFlow) load simultaneously whenever expression detection is used, plus `gra_net_compact` if the user/env selects `gra_net`.

### 3.3 Threading & `ScriptRunContext` Issues in Model Loading
1. **`_clean_problem_modules()` monkeypatch (`app.py:27-39`)**:
   - Streamlit 1.64.0's `script_runner.py:1027-1036` calls `keras.backend.clear_session()` after every script rerun whenever `"keras" in sys.modules`.
   - `app.py` replaces `_st_script_runner._clean_problem_modules` so Keras state isn't wiped while cached Keras models or Live Camera background threads are active.
   - **Risk**: Because this relies on monkeypatching a private Streamlit internal (`_st_script_runner._clean_problem_modules`), a Streamlit minor/patch upgrade that renames or caches `_clean_problem_modules` could silently re-enable `clear_session()` mid-inference.
2. **Thread-pool calls without `ScriptRunContext` (`app.py:9506-9604`)**:
   - `_run_with_timeout()` executes `_stage_decode_and_detect`, `_stage_predict_age_gender`, and `emotion_predictor.predict()` on a `ThreadPoolExecutor(max_workers=1)` thread lacking `ScriptRunContext`, while those functions invoke `@st.cache_resource` helpers (`detect_group_faces` -> `load_group_face_detector`, `predict_clientscan_face` -> `load_clientscan_model`, `predict_face` -> `load_model`).
   - `app.py:9506-9510` explicitly works around this by pre-calling `load_group_face_detector()` and `load_clientscan_model()` / `load_model()` on the Streamlit script thread first. However, **`LiveInferenceProcessor._attr_loop` (`app.py:9219-9222, 9281`)** still calls `load_clientscan_model()`, `load_model()`, and `cached_emotion_predictor()` directly from its daemon thread if not pre-warmed on the script thread!

### 3.4 Thread Oversubscription Between ONNX Runtime & TensorFlow
- `load_clientscan_model()` (`app.py:6160-6161`) sets:
  - `options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))`
  - `options.inter_op_num_threads = 1`
- TensorFlow (`gra_net` and `emotion_model.keras`) leaves `tf.config.threading.get_intra_op_parallelism_threads()` and `inter_op_parallelism_threads()` at **defaults** (typically matching all available cores, e.g., `16` locally or host vCPU count in containers).
- When multiple users run `session.run()` concurrently (no lock on ORT session) alongside TF `model.predict()` (`EmotionPredictor` or `GRA_Net`), ORT spin-wait / thread pools and TF Eigen thread pools compete for CPU cores — critical on 1–2 vCPU containers like Streamlit Community Cloud.

### 3.5 Git LFS & Model Registry Coupling
- `models/faceage_dino_fp32.onnx` (`1,219,158,136 B`) is tracked via Git LFS (`.gitattributes:6`).
- On Streamlit Community Cloud, cloning and pulling a `1.22 GB` LFS binary alongside 12 other unused `.keras` checkpoints in `models/` (`models/gra_net*.keras`, `models/paper_*.keras` totaling **~1.12 GB** of additional unused checkpoints tracked in `git ls-files models/`!) consumes > `2.3 GB` of container disk/clone bandwidth and increases cold-deploy failure risk before `app.py` even starts.
