# 04. Concurrency & Contention Audit

This audit evaluates request completion, prediction latency, CPU utilization, lock contention, thread safety, and memory scaling across 1, 2, 3, and 5 simultaneous users and repeated predictions.

Measured telemetry comes from [cpu_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/cpu_profiler.py) stored in [cpu_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/cpu_profile.json), plus the native crash observed during concurrent `inference/api_engine.py` testing.

> **Simulation vs. Deployment Scope**: Thread-pool benchmarks in `cpu_profiler.py` simulate concurrent user script threads sharing in-process cached model instances inside a `16`-CPU, `16 GiB` Windows host (`Python 3.11.9`). Live WebSocket handshakes against `streamlit run app.py` were also tested locally (`2` and `3` concurrent sessions). Neither local run replicates Streamlit Community Cloud container RAM/CPU limits directly.

---

## 1. Concurrency Benchmark Results (`multi_face.jpg`, 8 faces, warmed models)

### 1.1 AgeVision DINO ONNX + YuNet (`clientscan`, `include_emotion=False`)

| Scenario | Users | Completed / Total | Wall Time (ms) | Mean Latency (ms) | Max Latency (ms) | CPU Time (ms) | Effective Cores Used | Machine CPU % (16 cores) | `_YUNET_LOCK` Wait Sum / Max (ms) | Peak RSS (MB) | Peak Private (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `onnx_multi_1u` | `1` | `1 / 1` | `6,808.45` | `6,789.46` | `6,789.46` | `27,000.00` | `3.97` | `24.79%` | `0.00 / 0.00` | `1,366.30` | `1,838.15` |
| `onnx_multi_2u` | `2` | `2 / 2` | `11,548.39` | `11,482.24` | `11,529.58` | `57,578.12` | `4.99` | `31.16%` | `189.44 / 189.42` | `1,392.66` | `1,905.38` |
| `onnx_multi_3u` | `3` | `3 / 3` | `11,905.88` | `11,861.16` | `11,887.27` | `70,343.75` | `5.91` | `36.93%` | `261.78 / 159.76` | `1,434.82` | `1,928.66` |
| `onnx_multi_5u` | `5` | `5 / 5` | `13,613.02` | `13,466.04` | `13,603.41` | `108,984.38` | `8.01` | `50.04%` | `552.70 / 238.24` | `1,500.73` | `2,078.98` |

### 1.2 AgeVision DINO ONNX + YuNet + Emotion TTA-5 (`clientscan`, `include_emotion=True`)

| Scenario | Users | Completed / Total | Wall Time (ms) | Mean Latency (ms) | Age/Gender Mean (ms) | Emotion TTA-5 Mean (ms) | CPU Time (ms) | Effective Cores | `_YUNET_LOCK` Wait Sum / Max (ms) | Peak RSS (MB) | Peak Private (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `onnx_emo_multi_1u` | `1` | `1 / 1` | `4,179.99` | `4,174.21` | `3,558.31` | `527.21` | `16,640.62` | `3.98` | `0.00 / 0.00` | `1,801.94` | `2,720.23` |
| `onnx_emo_multi_2u` | `2` | `2 / 2` | `7,296.03` | `7,262.51` | `6,242.66` | `904.50` | `35,203.12` | `4.82` | `51.63 / 51.63` | `1,832.49` | `2,791.49` |
| `onnx_emo_multi_3u` | `3` | `3 / 3` | `10,226.03` | `10,112.50` | `8,775.74` | `1,201.20` | `57,968.75` | `5.67` | `131.55 / 91.58` | `1,874.47` | `2,811.55` |
| `onnx_emo_multi_5u` | `5` | `5 / 5` | `16,372.99` | `16,219.85` | `13,837.70` | `2,171.86` | `118,562.50` | `7.24` | `521.45 / 225.03` | **`1,946.41`** | **`2,963.94`** |

### 1.3 Repeated Multi-User Workload & `GRA_Net` Comparison

| Scenario | Users × Rounds | Completed / Total | Wall Time (ms) | Mean Latency (ms) | Effective Cores | Peak RSS (MB) | Peak Private (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `onnx_single_3u_5r` (`single_face.jpg` + Emotion TTA-5) | `3 × 5 = 15` | `15 / 15` | `6,167.53` | `1,208.14` | `6.02` | `1,796.65` | `2,733.05` |
| `granet_multi_3u` (`multi_face.jpg`, no Emotion) | `3 × 1 = 3` | `3 / 3` | `906.87` | `876.77` | `4.12` | `609.03` | `1,546.61` |

---

## 2. Identified Concurrency Bottlenecks & Bugs

### 2.1 Confirmed Critical Bug: Native C++ Crash in `inference/api_engine.py:67-68`
- **Observed crash**: When 5 threads simultaneously called `inference.api_engine.analyze()` with mixed-resolution inputs (`single_face.jpg` `200×200` and `multi_face.jpg` `1024×768`), the Python process terminated immediately with:
  - `Windows fatal exception: access violation` and `Windows fatal exception: code 0xc0000374` (heap corruption) at [inference/api_engine.py#L68](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/inference/api_engine.py#L68) (`_, detections = detector.detect(bgr)`).
- **Root cause**: `load_detector()` caches a single `cv2.FaceDetectorYN` C++ instance (`@lru_cache(maxsize=1)`), and `detect()` calls `detector.setInputSize((width, height))` followed by `detector.detect(bgr)` **without any mutex**. Concurrent calls from multiple FastAPI worker threads corrupt OpenCV's internal DNN input blob state.
- **Contrast with `app.py`**: `app.py:6193, 6224` wraps `detector.setInputSize` + `detector.detect` inside `with _YUNET_LOCK:`. Even on `5` concurrent users in `cpu_profiler.py`, `_YUNET_LOCK` waited at most `238.24 ms` max (`552.70 ms` total wait across 5 requests) on `1024×768` images — completely preventing the crash while introducing only minor wait on small/medium images (though on `12 MP` full-res images `625 ms` per user × 5 users = `~2.5 s` serialization wait!).

### 2.2 CPU Oversubscription & Latency Degradation Under 2–5 Users
- Notice how a single `8`-face `AgeVision ONNX` inference consumes **`~4.0` full CPU cores** (`effective_cores_used = 3.97`–`3.98`) because `load_clientscan_model()` sets `options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))` (`app.py:6160`).
- Even on a `16`-core local desktop CPU, going from `1` user (`4.18 s`) -> `2` users (`7.30 s`) -> `3` users (`10.23 s`) -> `5` users (`16.37 s`) scales almost linearly in latency because **ONNX Runtime sessions run concurrently without an inference concurrency semaphore**, causing `5 × 4 = 20` intra-op ONNX threads + TensorFlow Eigen threads (`EmotionPredictor` + `GRA_Net`) to thrash CPU caches and spin-wait.
- **Projected impact on 1–2 vCPU cloud containers (Streamlit Community Cloud)**:
  - On a `1` vCPU container, `1` group photo (`8` faces) that took `16.6 s`–`27.0 s` of CPU time on local hardware takes `~15–30+ seconds` for **1 user**, and `2–3` simultaneous users split `1` vCPU (`3 × 16.6 s ≈ 50+ seconds`!), triggering `app.py:8926` `_run_with_timeout(..., timeout_s=60.0)` timeouts!

### 2.3 `_run_with_timeout()` Thread-Abandonment Leak (`app.py:8926-8938`)
- `_run_with_timeout` creates a new `ThreadPoolExecutor(max_workers=1)` per stage (`decode/detect`, `age/gender`, `emotion`) and calls `executor.shutdown(wait=False, cancel_futures=True)` in `finally:`.
- In Python, a running thread inside `onnxruntime` C++ (`session.run`) or TensorFlow (`model.predict`) **cannot be cancelled or interrupted** once started. If `60 s` elapses on a slow/overloaded cloud CPU, `_run_with_timeout` raises `TimeoutError` to the UI while the background thread continues running and holding all image/tensor memory. When the user clicks **Retry analysis** (`app.py:9780, 10324`), a second concurrent inference thread piles on top of the still-running timed-out thread.

### 2.4 Lock Contention Summary
- `_YUNET_LOCK` (`app.py:6193`): `0–238 ms` wait on `1024×768`; scales directly with YuNet detection time (`625 ms` per `12 MP` image if not downscaled).
- `EmotionPredictor._model_lock` (`emotion/predictor.py:21, 49`): `RLock` around `self.model.predict(batch, batch_size=len(batch), verbose=0)`. Under 5 users on 8 faces, emotion latency increased from `527 ms` (`1u`) to `2,172 ms` (`5u`), serialized cleanly without crashes.
- **SQLite Write Contention (`app.py:7391-7393`)**: `data/app.db` uses `journal_mode = delete` (`busy_timeout = 5000`). Concurrent registered-user writes (`register_account`, `record_consent`, `save_history`, `save_emotion_history`) contend on SQLite's database-wide write lock; additionally `services/accounts.py:16` (`PBKDF2_ITERATIONS = 600_000`) consumes significant CPU during simultaneous sign-ins.
- **Live Camera WebRTC CPU Saturation**: `1` live stream (`1280×720`) consumed `4.03` CPU cores (`45.59 s` CPU in `11.32 s` wall for 30 frames). Even `1–2` concurrent WebRTC users saturate a cloud container's CPU, starving HTTP/WebSocket health checks (`/_stcore/health`) and other users' uploads.
