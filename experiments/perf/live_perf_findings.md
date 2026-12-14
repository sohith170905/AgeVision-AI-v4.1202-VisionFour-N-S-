# Live Camera Performance Discovery (`AGEVISION-LIVE-PERF-01`)

**Date:** 2026-12-04  
**Environment:** Windows 10/11, CPU-only (`13th Gen Intel(R) Core(TM) i5-1340P`, 12 cores: 4 P-cores + 8 E-cores, 16 logical threads; no NVIDIA GPU), Python 3.12 (`venv`), `streamlit 1.64.0`, `streamlit-webrtc 0.78.1`, `aiortc 1.15.0`, `av 17.1.0`, `onnxruntime 1.31.1`, `tensorflow 2.18.1`, `opencv-python 4.11.0`. (`openvino` is not installed.)

---

## 1. Current Live Camera Architecture & Transport

- **UI Entry Point:** `app.py` (`elif page == "📷 Live Camera":` around line `11800`) renders two modes (`Live Stream` / `Snapshot`) using a two-column layout: left stream card (`st-key-live-camera-stream-card`) and right `"Detected faces"` panel (`st-key-live-camera-controls-card`), plus camera selection/controls coordinated by `_CAM_COORDINATOR_TOP_JS` (`ui/live_camera_ui.py:544-1966`).
- **Transport:** Live Stream uses `streamlit_webrtc.webrtc_streamer(key="age_gender_live_stream", async_processing=True, ...)` (`app.py:12233-12262`) over a WebRTC peer connection (`aiortc`) backed by `streamlit_webrtc/process.py` (`AsyncMediaProcessTrack`).
  - Client media constraints (`app.py:12246` and `ui/live_camera_ui.py:1267`) request **`1280x720`** video.
  - Browser sends every video frame via WebRTC VP8 RTP -> Python `aiortc` decodes VP8 -> pushes `av.VideoFrame` into `AsyncMediaProcessTrack._in_queue` (unbounded `queue.Queue()`) -> calls `LiveInferenceProcessor.recv(frame)` (`app.py:9281-9336`).
  - `LiveInferenceProcessor.recv()` converts the `1280x720` `av.VideoFrame` to RGB ndarray -> `PIL.Image` -> `ui/live_camera_ui.py:draw_live_camera_detections()` -> `np.asarray` -> `av.VideoFrame.from_ndarray`, which `aiortc`/PyAV **re-encodes as VP8 `1280x720`** and streams back over WebRTC to the `<video>` element.
- **UI Polling Loops:** Two `@st.fragment(run_every=0.5)` fragments in `app.py:12286` and `12387` rerun every `500 ms` to render `render_live_metrics_bar` (`ui/face_select.py:565`) and right-hand detected face cards (`ui/live_camera_ui.py:266`).
- **FastAPI Backend Check:** `api/main.py` (`1-193`) only exposes `/health`, `/api/v1/models`, `/api/v1/analysis/status` (`/api/analysis/status`), and `/api/v1/analyze` (`/api/analyze`); it is optional (`scripts/run_app.ps1` starts only `streamlit run app.py` on port `8501`) and currently has no live streaming endpoint.

---

## 2. Full Per-Frame Backend Pipeline

Inside `LiveInferenceProcessor` (`app.py:8987-9336`):
1. **`recv()` (`app.py:9281-9336`):** Receives `1280x720` `av.VideoFrame`, snapshots latest frame into memory, draws rounded bounding boxes + labels + HUD text (`hud_text = f"Live · {cam_part}Proc {proc_fps:.1f} FPS · Inf {lat_ms:.0f} ms · {face_lbl}"` at `app.py:9317`) on the full `1280x720` image via Pillow RGBA compositing, and returns an `av.VideoFrame` for VP8 re-encoding.
2. **`_detect_loop()` (`app.py:9140-9211`):** Calls `detect_group_faces(img)` (`app.py:6179`), which delegates to `services/face_pipeline.py:detect_faces_with_meta(..., max_detect_side=1600)` — running **YuNet at full `1280x720`** without downscaling to `<= 480 px`, then updates `TemporalFaceTracker(threshold=0.25, window=5, age_alpha=0.35, max_missing=2, max_stale_s=0.40)`.
3. **`_attr_loop()` (`app.py:9212-9279`):**
   - Queries `tracker.pending_attr_targets(interval_s=0.48)` and `tracker.pending_emotion_targets(interval_s=1.35)` (`services/tracking.py`).
   - Calls `predict_face(crop, show_errors=False, backend=self.backend, source_image=full_image, bbox=px_box)` sequentially per face (`app.py:6703+`). Default backend (`config/model_registry.json`) is `agevision_onnx` (`models/faceage_dino_fp32.onnx`, **1.22 GB**). When `gra_net` is selected, `app.py:6792` calls **`model.predict(x, verbose=0)`** instead of a `@tf.function`-wrapped call (while `services/face_pipeline.py:520` already added `_invoke_keras_model()` for batch analysis).
   - When expression estimation is enabled, `app.py:9260` calls `emotion_predictor.predict(full_image, mode=EMOTION_TTA5, boxes=px_expr_boxes)` — running **5-crop `TTA5` augmentation in live mode**.

---

## 3. Model Loading, Warmup, Threading & Metric Semantics

- **Model Caching & Warmup:** Models are cached at process level (`@st.cache_resource` in `app.py:6118-6170` backed by `@lru_cache` singletons in `services/face_pipeline.py:115-207`) and are **not** reloaded per frame or rerun. `app.py:7845` triggers `start_background_warmup()` (`services/face_pipeline.py:210-236`), which warms YuNet + `agevision_onnx` (`(1, 3, 224, 224)`), though not `gra_net_compact` or `emotion`.
- **Keras Call Path:** `app.py:6792` (`predict_face` for `gra_net`) still uses `model.predict(x, verbose=0)` rather than direct/@`tf.function` invocation.
- **CPU Thread Contention (`services/analysis.py:13-62` & Intel Hybrid Architecture):** `configure_onnx_session_options` sets `intra_op_num_threads = 0` by default. Sweep measurements show explicit multi-E-core thread pinning causes extreme OpenMP barrier slowdown on this 12-core (4 P-core + 8 E-core) CPU (`threads=12` -> **3927 ms p50** vs `0` -> **488 ms p50**). Even with `intra_op_num_threads=0`, concurrent execution of `_detect_loop`, `_attr_loop`, PyAV VP8 video codec, and Streamlit `run_every=0.5` fragments causes heavy CPU contention.
- **Misleading HUD Metrics:**
  - `self.last_latency_ms = attr_ms` (`app.py:9277`) measures **only `_attr_loop` compute time**, excluding capture/transport/queue/detection/draw/WebRTC round-trip delay.
  - `self.last_fps` (`app.py:9173`) reflects `_detect_loop` iteration frequency rather than actual **results displayed per second** on the client.

---

## 4. Phase 0 CPU Micro-Benchmark Measurements (`test_fixtures/single_face.jpg` & `multi_face.jpg`)

| Stage / Operation | Config / Resolution | p50 (ms) | p95 (ms) | Mean (ms) | Notes |
|---|---|---:|---:|---:|---|
| YuNet cold load | — | — | — | 32.14 | One-time load |
| YuNet detect (`1280x720`, current `max_detect_side=1600`) | Full `1280x720` | 70.89 | 75.76 | 70.65 | 1 face detected |
| YuNet detect (`1280x720`, `max_detect_side=480`) | Scaled to `480x270` | 17.50 | 20.71 | 17.47 | **4.1x faster** |
| YuNet detect (native `480x270` input) | `480x270` | 9.93 | 11.20 | 9.97 | **7.1x faster** |
| YuNet detect (`multi_face`, longest side `480`) | `480x360`, 6 faces | 12.57 | 14.12 | 12.70 | Fast even with 6 faces |
| `agevision_onnx` cold load | `faceage_dino_fp32.onnx` | — | — | 3014.96 | 1.22 GB ONNX |
| `agevision_onnx` first call (unwarmed) | `(1,3,224,224)` | — | — | 687.76 | Warmup eliminates |
| `agevision_onnx` preprocess (1 face) | PIL `BICUBIC` 224x224 | 3.66 | 5.17 | 3.94 | Lightweight |
| `agevision_onnx` warm (`intra_op=0`, 1 face) | `ORT_SEQUENTIAL` | 487.97 | 532.17 | 499.09 | **Already ~490–532 ms per face** |
| `agevision_onnx` (`intra_op=4` / `6` / `8`) | Explicit threads | 764.9 / 599.6 / 666.1 | 775.5 / 651.7 / 725.9 | — | Slower than `0` |
| `agevision_onnx` (`intra_op=12`, P+E barrier) | All 12 cores | 3927.16 | 4796.96 | 4039.19 | **~8x regression from E-core stalls** |
| `gra_net_compact` cold load | `32x32` Keras | — | — | 1404.14 | — |
| `gra_net_compact` `model.predict(x, verbose=0)` | 1 face | 187.61 | 248.05 | 194.57 | High Keras `.predict` overhead |
| `gra_net_compact` `model(x, training=False)` eager | 1 face | 218.11 | 236.70 | 220.66 | TF eager dispatch overhead |
| `gra_net_compact` `@tf.function(reduce_retracing=True)` | 1 face | 22.92 | 24.71 | 23.02 | **8.2x faster than `.predict()`** |
| Emotion `AG-44B` (`EMOTION_TTA5`, current live path) | 1 face (5 crops) | 128.91 | 138.87 | 131.34 | TTA5 wastes 5x compute in live mode |
| Emotion `AG-44B` (`EMOTION_STANDARD`, single crop) | 1 face (1 crop) | 89.26 | 101.50 | 91.31 | 31% faster baseline; even faster w/ graph cache |
| Pillow `draw_live_camera_detections` (`1280x720`) | 1 box + HUD | 10.18 | 12.59 | 10.13 | Runs every WebRTC frame |
| Full Python `recv()` Pillow + `av.VideoFrame` (`1280x720`) | Excl. VP8 codec | 19.86 | 22.47 | 19.74 | Plus PyAV VP8 decode+encode cost |
| `480x270` JPEG q=60 encode + `cv2.imdecode` | ~3,772 bytes/frame | 11.28 | 17.46 | 13.42 | Minimal payload & CPU |

---

## 5. Root Causes Summary & Optimization Plan

1. **WebRTC Server-Side Re-Encoding & Queuing:** Coupled `<video>` playback to backend `recv()` (`1280x720` Pillow + VP8 encode/decode + unbounded `_in_queue`) delays video frames and creates frame backlogs when CPU saturates. Replacing the live inference transport with a native browser `<video>` + overlay `<canvas>` fed by a **single in-flight, newest-frame-only** HTTP endpoint (480 px JPEG q=0.6, 2 s AbortController timeout) decouples video rendering (`30 FPS` smooth native preview) from inference and eliminates frame queuing completely.
2. **Track TTL Too Short for `agevision_onnx` Latency (`max_stale_s=0.40 < 488 ms`):** Because one `agevision_onnx` pass takes `488–532 ms` (more under multi-face or CPU contention), tracks drop prematurely on almost every inference, preventing temporal caching/smoothing and causing repeated full ONNX passes. Increasing live `max_stale_s` to `~1.5 s`, caching tracked attributes for `~1.0 s` (or significant box movement), and running YuNet (`~10 ms`) every cycle eliminates redundant heavy inference on ~90% of cycles.
3. **Expensive Per-Cycle Defaults (`max_detect_side=1600`, `EMOTION_TTA5`, `model.predict`):** Live detection at 480 px cuts YuNet from `71 ms -> 10 ms`; switching live emotion from `TTA5` to `STANDARD` saves unnecessary 5-crop passes; `@tf.function` cuts `GRA_Net` from `188 ms -> 23 ms`.
4. **FP32 `agevision_onnx` Single-Face Baseline (`488 ms p50 / 532 ms p95`):** Because fresh/uncached `agevision_onnx` (`faceage_dino_fp32.onnx`, 1.22 GB) is already right at `~500 ms` per face before transport/detection overhead, Phase 4 CPU acceleration (`models/runtime/` quantized/optimized ONNX/OpenVINO copy passing strict 200-image parity: 100% gender match & `< 0.05 yr` mean age difference) should be benchmarked after Phases 1–3 to see whether it is needed to guarantee **p95 < 500 ms** even during uncached/2-face frames.
