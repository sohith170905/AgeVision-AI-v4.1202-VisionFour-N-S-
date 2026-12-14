# Live Camera Performance Engineering Report (`AGEVISION-LIVE-PERF-01`)

**Date:** 2026-12-04  
**Hardware / Runtime:** Windows CPU-only (`13th Gen Intel(R) Core(TM) i5-1340P`, 12 cores: 4 P-cores + 8 E-cores, 16 logical CPUs; no NVIDIA GPU), `venv` Python, Streamlit `1.64.0`, ONNX Runtime `1.31.1`, TensorFlow `2.18.1`, OpenCV `4.11.0` (`openvino` not installed).  
**Protected Models Status:** Bit-identical (`16/16` SHA-256 & byte-length matches vs [docs/model_hashes_before.json](../../docs/model_hashes_before.json), `0` mismatches).

---

## 1. Executive Summary

The Live Camera page (`http://127.0.0.1:8501/#live-camera`) suffered multi-second lag (`p95 = 15,962.85 ms` true E2E across a 60 s baseline run, `17,179.42 ms` over the active-face window, `drift = 209.57 ms -> 17,769.47 ms`, `+1,765.8 MB` RAM growth) caused by coupled WebRTC server-side VP8 re-encoding, unbounded frame queuing, an ONNX track TTL shorter than one inference pass, redundant full-resolution detection + 5-crop emotion TTA, Intel P/E-core OpenMP thread contention, and Streamlit fragment polling.

By decoupling live preview rendering (native browser `<video>` + overlay `<canvas>`) from a **single in-flight, latest-frame-superseding** same-origin HTTP pipeline (`/_agevision/live_frame`) with 480 px JPEG transport, temporal track caching, single-crop non-TTA emotion / `@tf.function` `GRA_Net`, and a bounded single-worker coordinator:

- **End-to-End Latency (`p95`)** dropped from **`15,962.85 ms`** (`17,179.42 ms` active-face stage window) to **`332.53 ms`** (**`97.9%` reduction**, well under the `500 ms` target).
- **End-to-End Latency (`p50`)** dropped to **`16.05 ms`** (`mean = 46.29 ms`, `max = 376.68 ms`).
- **Sustained Throughput:** **`10.90 FPS`** displayed (`654` sent / `654` displayed / `0` timeouts in 60.0 s at 15 FPS active source feed), meeting the `>= 8 FPS` target.
- **Zero Drift & Flat Memory:** `first_quarter_p95 = 301.84 ms -> last_quarter_p95 = 355.83 ms`, **`delta_rss = +0.6 MB`** (`1816.6 -> 1817.1 MB` vs `+1,765.8 MB` before).

Phase 4 quantized/compiled model export (`models/runtime/`) was **not needed**, because Phases 2–3 already satisfied `< 500 ms` p95 and `>= 8 FPS` using the unmodified protected FP32 models (`0.00` prediction drift).

---

## 2. Root Causes Identified

Measurements recorded in [live_perf_findings.md](live_perf_findings.md), [baseline.json](baseline.json), and browser verification established six concrete bottlenecks:

1. **WebRTC Server-Side Re-Encoding & Unbounded Queueing:** `streamlit_webrtc` streamed `1280x720` video through `aiortc`/PyAV VP8 decode -> Python `recv()` Pillow RGBA compositing (`19.86 ms` before VP8 codec cost) -> VP8 re-encode, pushing frames into an unbounded `_in_queue` faster than CPU inference could drain it (`max_dropped_per_cycle = 8`, E2E max `19,229.28 ms`).
2. **Track TTL Shorter Than Inference Time (`max_stale_s = 0.40 s < 487.97 ms`):** One warm `agevision_onnx` pass (`faceage_dino_fp32.onnx`, 1.22 GB) took `487.97 ms` p50 / `532.17 ms` p95 isolated. Because tracks expired after `0.40 s`, almost every cycle treated faces as stale and re-ran full ONNX inference instead of hitting the temporal cache.
3. **Oversized Live Detection & Multi-Crop / Eager Defaults:**
   - Running YuNet at full `1280x720` (`max_detect_side=1600`) cost `70.89 ms` p50 vs `9.93 ms` p50 at `480x270` (`7.1x` faster).
   - Running live emotion with `EMOTION_TTA5` (5 crops) cost `128.91 ms` p50 vs single-crop `EMOTION_STANDARD` (`89.26 ms` eagerly, **`8.36 ms`** under `@tf.function` graph caching).
   - `gra_net_compact` `.predict(x, verbose=0)` cost `187.61 ms` p50 vs `@tf.function(reduce_retracing=True)` at `22.92 ms` p50 (`8.2x` faster).
4. **Intel Hybrid P/E-Core Thread Contention:** Pinning ONNX `intra_op_num_threads=12` across 4 P-cores + 8 E-cores caused OpenMP barrier stalls of `3,927.16 ms` p50 (an `~8x` regression vs `intra_op=0` at `487.97 ms`). Combined with concurrent `_detect_loop`, `_attr_loop`, PyAV VP8 encoding, and Streamlit `run_every=0.5` fragment reruns, active-face `age_gender_ms` inflated to `1,358.36 ms` p50 / `8,221.35 ms` p95.
5. **Chromium `canvas.toBlob()` Latency Spike:** During live Chrome DevTools verification, `offCanvas.toBlob("image/jpeg", 0.6)` took **`952 ms`** per capture even in a visible tab. Switching capture to synchronous `offCanvas.toDataURL("image/jpeg", 0.6)` -> `Uint8Array` reduced `Capture / Encode` to **`5.7–5.9 ms` p50 (`7.6–8.8 ms` p95)**.
6. **UI Unmount Loop in Live Camera Coordinator:** `_CAM_COORDINATOR_TOP_JS` only checked for `stCameraInput` / `streamlit_webrtc` iframes; updating `MutationObserver` to recognize `#av-live-native-video` eliminated immediate `dom-unmount` stops when starting the native stream.

---

## 3. Changes Implemented

| File | Action | Purpose |
|---|---|---|
| [services/live_pipeline.py](../../services/live_pipeline.py) | Created | Single-latest-frame CPU live pipeline (`LIVE_MAX_SEND_SIDE=480`, `LIVE_DETECT_MAX_SIDE=480`, `LIVE_TRACK_TTL_S=1.5`, `LIVE_ATTR_INTERVAL_S=1.15`, `LIVE_EMOTION_INTERVAL_S=1.5`, `LIVE_BOX_CHANGE_RATIO=0.20`, `LIVE_ATTR_BUDGET_S=0.25`), `@tf.function` runners (`gra_net`, `EMOTION_STANDARD`), `warmup_live_models()`, `LiveClientSession`, `LiveCoordinatorService` (`max_workers=1`, slot supersession), and same-origin Starlette routes (`/_agevision/live_frame`, `/_agevision/live_ack`, `/_agevision/live_stop`, `/_agevision/live_timing`). |
| [services/live_timing.py](../../services/live_timing.py) | Created | Thread-safe rolling `LiveTimingTracker` (`maxlen=2000`), batched numeric-only CSV logger (`experiments/perf/live_timing.csv`, `batch_size=20`), client-timing backfill (`update_latest_client_timings`), and Developer Stage Timing HTML table renderer (`render_live_timing_debug_html`). |
| [app.py](../../app.py) | Modified | Mounted same-origin live routes (`mount_live_routes_on_streamlit()`), triggered non-blocking model warmup (`warmup_live_models(..., include_emotion=True)`), replaced WebRTC `Live Stream` + `run_every=0.5` fragments with native `<video>`/`<canvas>` stage + controller, kept `LiveInferenceProcessor` backend path fast and isolated for session-isolation tests, and added `"Developer: show live timing"` toggle (default `False`) in Settings -> Privacy. |
| [ui/live_camera_ui.py](../../ui/live_camera_ui.py) | Modified | Added native live video stage, overlay `<canvas>` renderer (`contain: layout style paint`, `ResizeObserver`, `1000 ms` stale auto-hide), `_NATIVE_LIVE_CONTROLLER_JS` (`toDataURL` JPEG q=`0.6`, `requestVideoFrameCallback`, single in-flight `fetch` + `2000 ms` `AbortController` timeout + piggybacked `prev_seq` client telemetry), and updated `_CAM_COORDINATOR_TOP_JS` (`#av-live-native-video`). |
| [ui/face_select.py](../../ui/face_select.py) | Modified | Updated Live Camera metric labels to `"Displayed FPS"` (`#metric-processed-fps`) and `"Latency (E2E)"` (`#metric-latency`) while preserving all DOM IDs. |
| [api/main.py](../../api/main.py) | Modified | Added RAM-only `/api/v1/live/frame` and `/api/v1/live/stop` endpoints backed by `LiveCoordinatorService`. |

Non-live pages (`Home`, `Analyze`, `Facial Emotion Detection`, `History`, `About AI`), the Live Camera `Snapshot` tab, and all protected model weights/preprocessing/post-processing were left untouched.

---

## 4. Before vs. After Benchmark Results

60-second benchmark comparison between the WebRTC baseline ([baseline.json](baseline.json)) and the optimized single-in-flight HTTP pipeline ([after.json](after.json)):

| Metric | Before (`baseline_webrtc`) | After (`live_http_single_inflight`) | Change |
|---|---:|---:|---|
| Duration | `60.41 s` | `60.00 s` | — |
| Frames Produced / Sent | `901` | `654` | — |
| Results Displayed | `645` | `654` (`0` timeouts) | `100%` completion |
| Displayed FPS | `10.68 FPS` | `10.90 FPS` | `+2.1%` (target `>= 8`) |
| True E2E Latency `p50` | `146.98 ms` (`2,314.00 ms` active window) | **`16.05 ms`** | **~`9.2x`–`144x` faster** |
| True E2E Latency `p95` | `15,962.85 ms` (`17,179.42 ms` active window) | **`332.53 ms`** | **`-97.9%`** (target `< 500 ms`) |
| True E2E Latency `mean` / `max` | `2,993.45 ms` / `19,229.28 ms` | **`46.29 ms` / `376.68 ms`** | **`-98.5%` mean** |
| 60 s Latency Drift (`Q1 p95 -> Q4 p95`) | `209.57 ms -> 17,769.47 ms` | `301.84 ms -> 355.83 ms` | Queue growth eliminated |
| Queue Drops (`mean / max` per cycle) | `0.78` / `8` | `0.00` (`max_in_flight = 1`) | Zero backlog |
| Track Cache Hit Rate | — (0.40 s TTL dropped tracks) | `90.7%` | ~9/10 frames skip ONNX |
| Memory Delta (`60 s`) | **`+1,765.8 MB`** (`195.2 -> 1961.0 MB`) | **`+0.6 MB`** (`1816.6 -> 1817.1 MB`) | Flat RSS |
| Machine CPU (`avg`) | `19.8%` (`191.3 s` CPU time) | `58.0%` (`556.95 s` CPU time) | Bounded to live worker |

### Per-Stage Breakdown (`after.json` Active-Face 60 s Run vs. `baseline.json` Active Window)

| Stage | Before `p50 / p95` (ms) | After `p50 / p95` (ms) |
|---|---:|---:|
| Capture / Encode | `32.31 / 52.22` | `4.81 / 9.39` |
| Network | `32.31 / 52.22` | `2.67 / 4.21` |
| Decode | `23.80 / 112.15` | `0.35 / 0.60` |
| Resize | `6.35 / 9.54` | `0.00 / 0.00` |
| Detect (`YuNet`) | `0.96 / 41.72` | `7.38 / 11.84` |
| Age / Gender (`agevision_onnx`) | `1,358.36 / 8,221.35` | `0.00 / 309.95` |
| Emotion | `0.00 / 0.00` | `0.00 / 0.00` |
| Serialize | `0.66 / 24.40` | `0.02 / 0.05` |
| Render | `12.86 / 26.48` | `0.01 / 0.01` |
| **End-to-End** | **`2,314.00 / 17,179.42`** | **`16.05 / 332.53`** |

*Note:* On empty/0-face frames ([after_phase23.json](after_phase23.json)), the loop ran at `14.93 FPS` (`p50 = 10.07 ms`, `p95 = 14.33 ms`, `delta_rss = -0.2 MB`). Multi-face & emotion functional case checks (`scratch/verify_live_cases.py`) passed: 6-face progressive fill converged across `285.35–312.24 ms/frame`, fresh single-face with emotion completed in `304.34 ms` (`emotion_ms = 8.36 ms`), cached repeat calls took `6.43–7.42 ms`, and a 4-request concurrent burst cleanly superseded 2 stale requests while completing 2.

---

## 5. Verification Summary

- **Full Test Suite:** `.\venv\Scripts\python.exe -m pytest tests deployment_optimization\tests -v --tb=short` -> **`96 passed, 2 warnings in 240.72s`** (`0` failures, `0` skipped).
- **Protected Model Hash Verification:** All `16/16` files in [docs/model_hashes_before.json](../../docs/model_hashes_before.json) matched both SHA-256 and byte count (`0` mismatches).
- **Prediction Parity (`test_fixtures/single_face.jpg` & `multi_face.jpg`):**
  - `inference.api_engine.analyze` (`Single/Group` path) remained deterministic across repeated calls (`single_face`: `Male`, `age=81`, `age_group=80-89`, `expression=Neutral`; `multi_face`: 8 faces unchanged).
  - Live `LiveCoordinatorService` on `single_face.jpg` matched `bbox={'x': 7, 'y': 0, 'width': 162, 'height': 198}`, `gender=Male`, `age=81`, `age_group=80-89`, and `emotion=Neutral`.
- **Real Chrome DevTools Verification (`http://127.0.0.1:8501/#live-camera`):**
  - Live webcam stream (`HP Wide Vision HD Camera`) ran with **`0` console errors** and HTTP **`200`** responses on `/_agevision/live_frame` (verified screenshots: [after_live_camera_active.png](after_live_camera_active.png), [after_live_timing_panel.png](after_live_timing_panel.png)).
  - Developer Live Stage Timing table displayed real browser telemetry (`Capture/Encode 5.7–5.9 ms p50`, `Network 9.0–9.7 ms p50`, `Render 0.1 ms p50`, `End-to-End 16.3–17.1 ms p50 / 33.9–35.6 ms p95`). Note: the physical laptop camera dropped hardware capture rate to `~1.0 FPS` in a dimly lit room (`"Too dark: face a light source"`), while Chrome background-tab throttling reduces `requestVideoFrameCallback` cadence when the tab is hidden/occluded.
  - Verified `Start -> Stop -> Start -> Stop -> Snapshot -> Live Stream` transitions and confirmed `"Developer: show live timing"` in Settings defaults to **OFF** (`False`) after testing.
- **Privacy & CSV Log Integrity Check:** Inspected [live_timing.csv](live_timing.csv) (`2,981` lines = `1` header + `2,980` rows); `0` malformed rows, containing strictly timestamps and numeric/mode metrics with zero image paths or pixel data written to disk.

---

## 6. Rollback Plan

Pre-optimization baseline state is preserved both in git commit `774cedde29acf59ac7ceca5ebba4ca236746d994` (`chore: pre-AGEVISION-LIVE-PERF-01 baseline checkpoint`) and in `_backup_live_perf_20261204/`.

To revert modified source files to the pre-optimization baseline:

```powershell
git checkout 774cedde29acf59ac7ceca5ebba4ca236746d994 -- api/main.py app.py ui/face_select.py ui/live_camera_ui.py
```

Or copy the preserved originals back from `_backup_live_perf_20261204/` (`api/main.py`, `app.py`, `ui/face_select.py`, `ui/live_camera_ui.py`) and restart Streamlit.
