"""CPU and concurrency profiler for AgeVision AI.

Measures latency, CPU utilization, thread counts, lock contention, and peak memory
under 1, 2, 3, and 5 simultaneous users (threads sharing cached model instances,
matching Streamlit's multi-session single-process server model) for:
  - AgeVision DINO ONNX + YuNet (default production path)
  - AgeVision DINO ONNX + YuNet + Emotion TTA-5 (full pipeline)
  - GRA_Net Compact (TF) + YuNet
  - Synthetic LiveInferenceProcessor frame load (1 vs 2 concurrent streams)
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import pathlib
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
LOGS_DIR = pathlib.Path(__file__).resolve().parents[1] / "logs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment_optimization.profiling.memory_profiler import (  # noqa: E402
    PeakMemorySampler,
    get_process_memory_mb,
)


class _ContentionTracker:
    """Wraps a threading.Lock to measure acquisition wait time without altering semantics."""

    def __init__(self, inner_lock: threading.Lock | threading.RLock):
        self._inner = inner_lock
        self._record_lock = threading.Lock()
        self.waits_ms: list[float] = []

    def __enter__(self):
        t0 = time.perf_counter()
        self._inner.acquire()
        wait_ms = (time.perf_counter() - t0) * 1000.0
        with self._record_lock:
            self.waits_ms.append(wait_ms)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._inner.release()


def _build_runtime(load_onnx: bool = True, load_gra: bool = False, load_emotion: bool = False):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import cv2
    from core.model_registry import load_registry, resolve_model_path
    from inference.api_engine import detect as api_detect, load_cached_emotion_assets, load_detector
    from services.analysis import configure_tf_threads, get_cpu_thread_budget

    reg = load_registry(REPO_ROOT)
    detector = load_detector()
    yunet_lock = _ContentionTracker(threading.Lock())

    ort_session = None
    ort_input_name = None
    if load_onnx:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = get_cpu_thread_budget()
        opts.inter_op_num_threads = 1
        onnx_path = resolve_model_path(REPO_ROOT, reg["models"]["agevision_onnx"])
        ort_session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        ort_input_name = ort_session.get_inputs()[0].name

    gra_model = None
    if load_gra:
        import tensorflow as tf
        configure_tf_threads(tf)
        from gra_net import _GatedBlend
        gra_path = resolve_model_path(REPO_ROOT, reg["models"]["gra_net_compact"])
        gra_model = tf.keras.models.load_model(gra_path, compile=False, custom_objects={"_GatedBlend": _GatedBlend})

    emotion_predictor = None
    if load_emotion:
        from emotion.predictor import EmotionPredictor
        emo_model, classes, _ = load_cached_emotion_assets()
        emotion_predictor = EmotionPredictor(emo_model, classes, api_detect)

    return {
        "detector": detector,
        "yunet_lock": yunet_lock,
        "ort_session": ort_session,
        "ort_input_name": ort_input_name,
        "gra_model": gra_model,
        "emotion_predictor": emotion_predictor,
    }


def _execute_user_pipeline(runtime: dict[str, Any], image_bytes: bytes, backend: str, include_emotion: bool) -> dict[str, Any]:
    import numpy as np
    from PIL import Image
    from inference.api_engine import detect as api_detect
    from services.analysis import inference_slot
    from services.uploads import decode_image
    from services.quality import image_quality, face_quality

    t0 = time.perf_counter()
    img = decode_image(image_bytes, max_bytes=16 * 1024 * 1024, max_pixels=40_000_000)
    t_dec = (time.perf_counter() - t0) * 1000.0

    with inference_slot(timeout_s=120.0):
        t1 = time.perf_counter()
        with runtime["yunet_lock"]:
            boxes = api_detect(img)[:80]
        t_det = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        preds = []
        if backend == "clientscan":
            session = runtime["ort_session"]
            inp_name = runtime["ort_input_name"]
            mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
            for x, y, bw, bh in boxes:
                px, py = int(bw * 0.10), int(bh * 0.10)
                crop = img.crop((max(0, x - px), max(0, y - py), min(img.width, x + bw + px), min(img.height, y + bh + py)))
                rgb_crop = crop if crop.mode == "RGB" else crop.convert("RGB")
                resized = rgb_crop.resize((224, 224), Image.Resampling.BICUBIC)
                pixels = np.asarray(resized, dtype=np.float32) / 255.0
                tensor = np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1)[None, ...])
                age_logits, gender_logits = session.run(None, {inp_name: tensor})
                preds.append((age_logits.shape, gender_logits.shape))
        else:
            model = runtime["gra_model"]
            for x, y, bw, bh in boxes:
                px, py = int(bw * 0.20), int(bh * 0.20)
                crop = img.crop((max(0, x - px), max(0, y - py), min(img.width, x + bw + px), min(img.height, y + bh + py)))
                rgb_crop = crop if crop.mode == "RGB" else crop.convert("RGB")
                arr = np.asarray(rgb_crop.resize((32, 32)), dtype=np.float32)[None, ...] / 255.0
                outs = model.predict(arr, verbose=0)
                preds.append(len(outs))
        t_ag = (time.perf_counter() - t2) * 1000.0

        t_emo = 0.0
        emo_res = []
        if include_emotion and boxes and runtime["emotion_predictor"] is not None:
            from emotion.tta import TTA5
            t3 = time.perf_counter()
            emo_res = runtime["emotion_predictor"].predict(img, mode=TTA5, boxes=tuple(boxes))
            t_emo = (time.perf_counter() - t3) * 1000.0

    image_quality(img)
    for b in boxes:
        face_quality(img, b)

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "faces": len(boxes),
        "preds": len(preds),
        "emotions": len(emo_res),
        "decode_ms": round(t_dec, 2),
        "detect_ms": round(t_det, 2),
        "age_gender_ms": round(t_ag, 2),
        "emotion_ms": round(t_emo, 2),
        "total_ms": round(total_ms, 2),
    }


def _benchmark_concurrency(
    users: int,
    backend: str,
    include_emotion: bool,
    fixture_name: str,
    rounds: int = 1,
) -> dict[str, Any]:
    runtime = _build_runtime(
        load_onnx=(backend == "clientscan"),
        load_gra=(backend == "gra_net"),
        load_emotion=include_emotion,
    )
    payload = (REPO_ROOT / "test_fixtures" / fixture_name).read_bytes()

    # Warm once so cold-start load is separated from inference concurrency
    _execute_user_pipeline(runtime, payload, backend, include_emotion)
    runtime["yunet_lock"].waits_ms.clear()

    mem_before = get_process_memory_mb()
    threads_before = threading.active_count()
    barrier = threading.Barrier(users)
    per_request_results: list[dict[str, Any]] = []
    errors: list[str] = []

    def _worker(uid: int):
        barrier.wait()
        out = []
        for _ in range(rounds):
            out.append(_execute_user_pipeline(runtime, payload, backend, include_emotion))
        return out

    cpu_t0 = time.process_time()
    wall_t0 = time.perf_counter()
    with PeakMemorySampler(interval_s=0.01) as sampler:
        with concurrent.futures.ThreadPoolExecutor(max_workers=users) as pool:
            futs = [pool.submit(_worker, i) for i in range(users)]
            for f in futs:
                try:
                    per_request_results.extend(f.result(timeout=120))
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
    wall_s = time.perf_counter() - wall_t0
    cpu_s = time.process_time() - cpu_t0
    mem_after = get_process_memory_mb()

    latencies = [r["total_ms"] for r in per_request_results]
    ag_lat = [r["age_gender_ms"] for r in per_request_results]
    emo_lat = [r["emotion_ms"] for r in per_request_results]
    yunet_waits = list(runtime["yunet_lock"].waits_ms)

    cpu_count = os.cpu_count() or 1
    return {
        "users": users,
        "rounds": rounds,
        "total_requests": users * rounds,
        "completed": len(per_request_results),
        "failed": len(errors),
        "errors": errors,
        "backend": backend,
        "include_emotion": include_emotion,
        "fixture": fixture_name,
        "wall_ms": round(wall_s * 1000.0, 2),
        "cpu_time_ms": round(cpu_s * 1000.0, 2),
        "effective_cores_used": round(cpu_s / max(wall_s, 1e-6), 2),
        "cpu_util_pct_of_machine": round((cpu_s / max(wall_s * cpu_count, 1e-6)) * 100.0, 2),
        "latency_ms": {
            "min": round(min(latencies), 2) if latencies else 0.0,
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "median": round(statistics.median(latencies), 2) if latencies else 0.0,
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "age_gender_mean_ms": round(statistics.mean(ag_lat), 2) if ag_lat else 0.0,
        "emotion_mean_ms": round(statistics.mean(emo_lat), 2) if emo_lat else 0.0,
        "yunet_lock_waits_ms": {
            "count": len(yunet_waits),
            "max": round(max(yunet_waits), 2) if yunet_waits else 0.0,
            "sum": round(sum(yunet_waits), 2) if yunet_waits else 0.0,
        },
        "threads_before": threads_before,
        "threads_after": threading.active_count(),
        "mem_before": mem_before,
        "mem_after": mem_after,
        "peak_rss_mb": sampler.max_rss_mb,
        "peak_private_mb": sampler.max_private_mb,
    }


def _run_subprocess_case(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, __file__, *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[-800:], "returncode": proc.returncode}
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else {"raw": proc.stdout[-500:]}


def run_all() -> dict[str, Any]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("onnx_multi_1u", ["--case", "1", "clientscan", "0", "multi_face.jpg", "1"]),
        ("onnx_multi_2u", ["--case", "2", "clientscan", "0", "multi_face.jpg", "1"]),
        ("onnx_multi_3u", ["--case", "3", "clientscan", "0", "multi_face.jpg", "1"]),
        ("onnx_multi_5u", ["--case", "5", "clientscan", "0", "multi_face.jpg", "1"]),
        ("onnx_emo_multi_1u", ["--case", "1", "clientscan", "1", "multi_face.jpg", "1"]),
        ("onnx_emo_multi_2u", ["--case", "2", "clientscan", "1", "multi_face.jpg", "1"]),
        ("onnx_emo_multi_3u", ["--case", "3", "clientscan", "1", "multi_face.jpg", "1"]),
        ("onnx_emo_multi_5u", ["--case", "5", "clientscan", "1", "multi_face.jpg", "1"]),
        ("onnx_single_3u_5r", ["--case", "3", "clientscan", "1", "single_face.jpg", "5"]),
        ("granet_multi_3u", ["--case", "3", "gra_net", "0", "multi_face.jpg", "1"]),
    ]
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_count": os.cpu_count(),
        "cases": {},
    }
    log_lines = [f"CPU & Concurrency Profiling Run: {report['timestamp_utc']} | CPU={report['cpu_count']}"]
    for name, cli_args in cases:
        print(f"[cpu_profiler] Running {name}...", flush=True)
        res = _run_subprocess_case(cli_args)
        report["cases"][name] = res
        log_lines.append(f"[{name}] {json.dumps(res)}")
        print(f"[cpu_profiler] Done {name}: wall={res.get('wall_ms')}ms peak_rss={res.get('peak_rss_mb')}MB", flush=True)

    (LOGS_DIR / "cpu_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (LOGS_DIR / "cpu_profile.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    if len(sys.argv) >= 7 and sys.argv[1] == "--case":
        users = int(sys.argv[2])
        backend = sys.argv[3]
        include_emotion = bool(int(sys.argv[4]))
        fixture_name = sys.argv[5]
        rounds = int(sys.argv[6])
        res = _benchmark_concurrency(users, backend, include_emotion, fixture_name, rounds=rounds)
        print(json.dumps(res, ensure_ascii=False))
        return
    run_all()


if __name__ == "__main__":
    main()
