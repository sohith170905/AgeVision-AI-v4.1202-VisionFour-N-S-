# 02. Memory Profiling

All measurements in this report were collected locally on Windows (`Python 3.11.9`, `16` logical CPUs, `16 GiB` host RAM) via isolated subprocess execution in [memory_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/memory_profiler.py), saved to [memory_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/memory_profile.json).

> **Metric note (Windows)**: `rss_mb` is OS Working Set (`WorkingSetSize`), `peak_rss_mb` is `PeakWorkingSetSize`, and `private_mb` is committed virtual/private memory (`PrivateUsage`). On Linux containers (such as Streamlit Community Cloud or Docker), committed anonymous memory plus active file-backed pages count directly against the cgroup memory limit.

---

## 1. Startup & Baseline Memory Measurements

| Measurement Stage | RSS / Working Set (MB) | Peak RSS (MB) | Private Committed (MB) | Load / Setup Time (ms) | Notes |
|---|---:|---:|---:|---:|---|
| Bare Python 3.11 (`baseline_python`) | `24.89` | `24.89` | `15.59` | `0.03` | Interpreter baseline, 1 thread |
| Dashboard imports (`dashboard_imports`) | `144.95` | `144.95` | `600.30` | `1,342.04` | Imports `streamlit`, `altair`, `cv2`, `numpy`, `pandas`, `sqlalchemy`, `PIL` (`+119.92 MB` RSS) |
| Live `streamlit run app.py` after `/_stcore/health` | `63.82` (`59.14` server + `4.68` venv stub) | `81.05` | `48.87` | `1,800.69` | Auth screen only; dashboard deps lazy-loaded after login/guest entry |
| Live `streamlit run app.py` after 3 WebSocket clients | `121.27` (`116.59` server + `4.68` venv stub) | `121.47` | `575.63` | — | 3 simultaneous sessions on auth gate, before any model load |

### Key Observation on Startup
Lazy imports (`_load_dashboard_dependencies()` at `app.py:7899`, lazy `import onnxruntime` at `app.py:6146`, lazy `import tensorflow` at `app.py:6119` and `emotion/model_loader.py:44`) keep cold startup RSS low (`63.82 MB`). However, once users enter the dashboard and submit the first image, memory jumps dramatically.

---

## 2. Per-Model Memory Footprint (Isolated Subprocesses)

Each model was loaded in a fresh Python subprocess to isolate its true incremental RAM from prior allocator pools:

| Model / Asset | On-Disk Size | Before Load RSS (MB) | After Load RSS (MB) | Peak Load RSS (MB) | After Load Private (MB) | Load Time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **YuNet** (`face_detection_yunet_2023mar.onnx`) | `0.22 MiB` | `43.88` | `46.11` | `111.29` (after infer) | `512.44` (`559.44` after infer) | `5.03` |
| **Haar Cascade** (`haarcascade_frontalface_default.xml`) | — | `45.23` | `46.62` | `104.46` (after infer) | `514.40` (`571.21` after infer) | `35.71` |
| **AgeVision DINO ONNX** (`faceage_dino_fp32.onnx`) | `1,162.68 MiB` (`1.22 GB`) | `63.86` | **`1,245.36`** | **`1,261.02`** | **`1,705.84`** (`1,721.68` peak) | `2,211.92` |
| **GRA_Net Compact** (`gra_net_age_tuned.keras`, TF 2.18.1) | `52.83 MiB` | `38.71` | `478.82` (`409.00` TF import) | `535.47` | `1,418.30` (`1,320.01` TF import) | `23,168.84` (`22,077.20` TF import + `1,091.64` model) |
| **Expression CNN** (`emotion_model.keras`, TF 2.18.1) | `4.88 MiB` | `47.16` | `452.27` | `452.28` | `1,364.29` | `6,896.52` |

### Combined Runtime Memory (TensorFlow + ONNX Runtime Co-Residency)

Because `agevision_onnx` is the default age/gender model (`config/model_registry.json:7`) while `expression_v1` (`emotion/model_loader.py`) runs on **TensorFlow/Keras**, enabling "Also estimate facial expression" or opening **Facial Emotion Detection** loads **both runtimes in the same Streamlit process**:

| Combined Runtime Stage | RSS (MB) | Peak RSS (MB) | Private Committed (MB) |
|---|---:|---:|---:|
| `combined_onnx_plus_emotion` — Start (`cv2` + `ort` imported) | `63.78` | `63.78` | `525.43` |
| `combined_onnx_plus_emotion` — After YuNet | `65.52` | `65.52` | `525.79` |
| `combined_onnx_plus_emotion` — After AgeVision DINO ONNX | `1,246.95` | `1,262.70` | `1,706.09` |
| `combined_onnx_plus_emotion` — After Expression CNN (TF) | **`1,652.21`** | `1,652.21` | **`2,557.89`** |
| `combined_onnx_plus_emotion` — During/After `multi_face.jpg` (8 faces, TTA-5) | **`1,777.54`** | **`1,785.74`** | **`2,695.39`** (`2,700.77` peak) |
| `combined_onnx_plus_emotion` — After `gc.collect()` | `1,777.53` | `1,785.74` | `2,695.36` |
| `combined_all_models` (YuNet + Haar + ONNX + GRA_Net + Emotion) | `1,698.08` | `1,733.53` | `2,628.55` |

**Confirmed Finding**: TensorFlow and ONNX Runtime do **not** share memory pools or arenas. Loading AgeVision ONNX (`~1.18 GB` RSS delta) alongside TensorFlow + Expression CNN (`~405 MB` RSS delta, `~852 MB` private delta) raises idle co-resident RSS to **`1.65 GB`** (`2.56 GB` private) and single-request group inference RSS to **`1.79 GB`** (`2.70 GB` private) — **before counting any concurrent users or large uploaded images**.

---

## 3. Inference & TTA-5 Memory Impact

- **AgeVision ONNX Inference (`agevision_onnx`)**:
  - Single face (`single_face.jpg`): `1,245.36 MB -> 1,281.16 MB` RSS (`+35.80 MB`), `336.79 ms`.
  - Group photo (`multi_face.jpg`, `8` faces): `1,281.16 MB -> 1,347.91 MB` peak RSS (`+66.75 MB`), `6,667.12 ms`.
  - After `gc.collect()`: `1,347.39 MB` RSS (ONNX Runtime CPU memory arena retains allocated buffers for reuse).
- **Emotion CNN Standard vs TTA-5 (`emotion_tf`, `8` faces on `multi_face.jpg`)**:
  - Standard (`1` view per face): `452.27 MB -> 520.38 MB` RSS (`523.95 MB` peak), `1,576.17 ms`.
  - TTA-5 (`5` views per face): `520.38 MB -> 530.23 MB` RSS (`538.42 MB` peak), `1,817.30 ms`.
  - **Finding**: For the `48x48x1` Emotion CNN, the `(5, 48, 48, 1)` TTA-5 batch itself adds modest tensor memory (`~14.5 MB` peak delta, `~241 ms` extra latency on 8 faces) compared to Standard mode. The much larger memory and CPU waste in emotion inference comes from `emotion/preprocessing.py:27` converting the **full source image** RGB -> BGR once per face!

---

## 4. Image Preprocessing & Export Memory Copies

Measured in `image_preprocessing_copies` (with **only** YuNet loaded — no AgeVision ONNX or TensorFlow loaded):

| Test Image | Payload (KB) | Dimensions | Faces Detected | Decode (ms) | Full-Res YuNet (ms) | Emotion Prep 10 Faces (ms) | Annotated PNG (KB) | RSS Before (MB) | RSS After (MB) | Peak RSS (MB) | Tracemalloc Peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `200x200_single` | `7.73` | `200×200` | `1` | `0.63` | `7.24` | `1.10` | `58.43` | `51.86` | `58.55` | `100.60` | `0.88` |
| `1024x768_multi` | `40.48` | `1024×768` | `8` | `3.21` | `43.51` | `31.11` | `168.09` | `58.55` | `101.85` | `116.88` | `15.12` |
| `4000x3000_12MP` | `528.34` | `4000×3000` | `80` (cap) | `42.97` | `624.69` | `471.69` | `788.17` | `95.84` | **`758.85`** | **`997.02`** | **`229.03`** |

**Confirmed Bottleneck**: On a `12 MP` photo (`4000×3000`, well under `MAX_IMAGE_PIXELS = 40_000_000`), preprocessing + full-res YuNet + per-face full-image RGB->BGR conversion (`emotion/preprocessing.py:27`) + `CV_64F` Laplacian (`services/quality.py:24`) + RGBA `Image.alpha_composite` (`ui/live_camera_ui.py:180`) spiked process RSS by **`+901.18 MB`** (`95.84 MB -> 997.02 MB` peak) and left RSS elevated at `758.85 MB`!

---

## 5. Repeated Predictions & `postScriptGC = false`

Measured across 25 repeated `multi_face.jpg` full analyses (AgeVision ONNX + Emotion TTA-5 + Quality) with no `gc.collect()` (simulating `.streamlit/config.toml` `postScriptGC = false`), followed by 30 `gra_model.predict()` calls:

| Iteration / Step | RSS (MB) | Peak RSS (MB) | Private Committed (MB) | Tracemalloc Current (MB) | Tracemalloc Peak (MB) |
|---|---:|---:|---:|---:|---:|
| Combined Pipeline Iter 1 | `1,825.29` | `1,839.36` | `2,770.15` | `1.58` | `16.64` |
| Combined Pipeline Iter 5 | `1,835.49` | `1,859.84` | `2,779.82` | `1.87` | `17.05` |
| Combined Pipeline Iter 10 | `1,838.69` | `1,864.29` | `2,782.71` | `2.29` | `17.36` |
| Combined Pipeline Iter 15 | `1,841.79` | `1,866.85` | `2,786.64` | `1.51` | `17.49` |
| Combined Pipeline Iter 20 | `1,841.80` | `1,867.44` | `2,786.63` | `1.96` | `17.49` |
| Combined Pipeline Iter 25 | `1,842.39` | `1,868.03` | `2,787.21` | `2.38` | `17.49` |
| After explicit `gc.collect()` | `1,842.39` | `1,868.03` | `2,787.21` | `1.27` | — |
| `gra_net` 30× `model.predict()` start | `1,849.16` | `1,868.03` | `2,796.21` | — | — |
| `gra_net` 30× `model.predict()` end | `1,860.48` | `1,868.03` | `2,807.66` | — | — |
| After `gc.collect()` | `1,860.48` | `1,868.03` | `2,807.66` | — | — |

**Findings**:
- Python heap (`tracemalloc_cur_mb`) stayed bounded (`1.58 MB -> 2.38 MB`, dropping to `1.27 MB` after `gc.collect()`), confirming `postScriptGC = false` retains ~`1.1 MB` of uncollected Python cycles per test loop, while native/C++ allocations (ONNX Runtime arena + TensorFlow/Keras `model.predict()` internal tensors) grew slightly (`+17.1 MB` over 25 multi-face runs, `+11.3 MB` over 30 `gra_net` `predict()` calls) and plateaued near `~1.86 GB` RSS (`~2.81 GB` private) without an unbounded leak in the inference loop itself.
- **However**, in the Streamlit UI (`app.py`), `st.session_state` retains `_cached_single_bundle`, `_cached_group_bundle`, `emotion_upload_cache` + `emotion_cache`, and `live_snapshot_*` **per active user session** until the user leaves that route (`_clear_inactive_page_caches` at `app.py:10749`) or uploads a new image — multiplying image/annotated-PNG/base64 memory by the number of concurrent active sessions.

---

## 6. WebRTC Camera Resource Consumption (`webrtc_camera`)

Simulating 30 frames at `1280×720` with YuNet + AgeVision ONNX + `draw_live_camera_detections()` (matching `LiveInferenceProcessor` cadence):
- **Wall time for 30 frames**: `11,316.20 ms` (`377.20 ms/frame` mean, `3,527.54 ms` max frame)
- **CPU time**: `45,593.75 ms` (`4.03×` wall time — saturating 4 cores on one stream!)
- **Memory**: `1,270.25 MB -> 1,344.66 MB` RSS (`1,361.50 MB` peak RSS, `1,836.59 MB` peak private)
- Furthermore, in `app.py:9059-9070`, each active `LiveInferenceProcessor` spawns 2 daemon threads (`AgeVisionLiveDetect`, `AgeVisionLiveAttr`) plus `aiortc` media threads, copies every incoming `1280×720` frame (`rgb.copy()` at `app.py:9316`), and allocates full-frame `RGBA` + `alpha_composite` overlays in `draw_live_camera_detections()` on every frame (`ui/live_camera_ui.py:65-180`).
