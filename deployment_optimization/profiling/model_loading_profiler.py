"""Model loading profiler for AgeVision AI.

Measures:
  1. Isolated cold-start load time and RAM delta for each model in the app.
  2. Streamlit @st.cache_resource cache hit/miss behavior across reruns via AppTest.
  3. Concurrent cold-start behavior of @st.cache_resource vs uncached InferenceSession.
  4. Duplicate/redundant model/detector existence across app.py, emotion/, inference/, face_detector.py.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile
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


def _load_one_isolated(target: str) -> dict[str, Any]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from core.model_registry import load_registry, resolve_model_path

    reg = load_registry(REPO_ROOT)
    m_before = get_process_memory_mb()
    t0 = time.perf_counter()

    with PeakMemorySampler() as sampler:
        if target == "yunet":
            import cv2
            p = resolve_model_path(REPO_ROOT, reg["models"]["yunet"])
            obj = cv2.FaceDetectorYN_create(str(p), "", (320, 320), 0.60, 0.30, 5000)
            size_mb = round(p.stat().st_size / (1024**2), 2)
        elif target == "haar":
            import cv2
            p = pathlib.Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            obj = cv2.CascadeClassifier(str(p))
            size_mb = round(p.stat().st_size / (1024**2), 2)
        elif target == "agevision_onnx":
            import onnxruntime as ort
            p = resolve_model_path(REPO_ROOT, reg["models"]["agevision_onnx"])
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            opts.inter_op_num_threads = 1
            obj = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
            size_mb = round(p.stat().st_size / (1024**2), 2)
        elif target == "gra_net_compact":
            import tensorflow as tf
            from gra_net import _GatedBlend
            p = resolve_model_path(REPO_ROOT, reg["models"]["gra_net_compact"])
            obj = tf.keras.models.load_model(p, compile=False, custom_objects={"_GatedBlend": _GatedBlend})
            size_mb = round(p.stat().st_size / (1024**2), 2)
        elif target == "expression_v1":
            from emotion.model_loader import load_emotion_assets
            p = resolve_model_path(REPO_ROOT, reg["models"]["expression_v1"])
            obj = load_emotion_assets()
            size_mb = round(p.stat().st_size / (1024**2), 2)
        elif target == "duplicate_onnx_x2":
            # Measure what happens if 2 InferenceSessions of faceage_dino_fp32.onnx exist simultaneously
            import onnxruntime as ort
            p = resolve_model_path(REPO_ROOT, reg["models"]["agevision_onnx"])
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            s1 = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
            m_mid = get_process_memory_mb()
            s2 = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
            m_end = get_process_memory_mb()
            return {
                "target": target,
                "disk_size_mb": round(p.stat().st_size / (1024**2), 2),
                "before": m_before,
                "after_first": m_mid,
                "after_second": m_end,
                "peak": {"rss_mb": sampler.max_rss_mb, "private_mb": sampler.max_private_mb},
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "same_object": s1 is s2,
            }
        else:
            raise ValueError(f"Unknown target: {target}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    m_after = get_process_memory_mb()
    _ = obj  # keep alive until after measurement
    return {
        "target": target,
        "disk_size_mb": size_mb,
        "load_ms": round(elapsed_ms, 2),
        "before": m_before,
        "after": m_after,
        "peak": {"rss_mb": sampler.max_rss_mb, "private_mb": sampler.max_private_mb},
        "delta_rss_mb": round(m_after["rss_mb"] - m_before["rss_mb"], 2),
        "delta_private_mb": round(m_after["private_mb"] - m_before["private_mb"], 2),
        "peak_delta_rss_mb": round(sampler.max_rss_mb - m_before["rss_mb"], 2),
        "threads_after": threading.active_count(),
    }


def _probe_streamlit_cache_behavior() -> dict[str, Any]:
    """Run AppTest across multiple sessions/reruns and inspect cache_resource reuse."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = pathlib.Path(tmpdir) / "cache_probe.db"
        os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"

        m0 = get_process_memory_mb()
        t0 = time.perf_counter()
        at1 = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60).run()
        t_auth = (time.perf_counter() - t0) * 1000.0
        m_auth = get_process_memory_mb()

        # Click Continue as Guest
        t1 = time.perf_counter()
        next(b for b in at1.button if b.label == "Continue as Guest").click().run()
        t_guest = (time.perf_counter() - t1) * 1000.0
        m_guest = get_process_memory_mb()

        # Navigate to Single Person and rerun multiple times (no inference triggered yet)
        nav = next(r for r in at1.radio if r.label == "Navigation")
        nav.set_value("🔍 Analyze").run()
        sub = next(r for r in at1.radio if r.label == "Analyze")
        sub.set_value("Single Person").run()
        m_analyze_page = get_process_memory_mb()

        # Check a second simulated user session via separate AppTest instance
        at2 = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60).run()
        next(b for b in at2.button if b.label == "Continue as Guest").click().run()
        m_second_session = get_process_memory_mb()

        # Test @st.cache_resource behavior directly for concurrent first-call misses
        call_counter = {"count": 0}
        counter_lock = threading.Lock()

        @st.cache_resource
        def _slow_resource(key: str):
            with counter_lock:
                call_counter["count"] += 1
            time.sleep(0.25)
            return {"key": key, "id": object()}

        barrier = threading.Barrier(3)
        results = []

        def _hit():
            barrier.wait()
            t_start = time.perf_counter()
            val = _slow_resource("probe")
            return id(val), (time.perf_counter() - t_start) * 1000.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_hit) for _ in range(3)]
            results = [f.result() for f in futs]

        unique_ids = len({r[0] for r in results})

        return {
            "app_test_auth_ms": round(t_auth, 2),
            "app_test_guest_ms": round(t_guest, 2),
            "mem_before_apptest": m0,
            "mem_after_auth": m_auth,
            "mem_after_guest": m_guest,
            "mem_after_analyze_page": m_analyze_page,
            "mem_after_second_session": m_second_session,
            "at1_exceptions": [str(e.value) for e in at1.exception],
            "at2_exceptions": [str(e.value) for e in at2.exception],
            "concurrent_cache_resource_probe": {
                "invocations_on_3_simultaneous_cold_misses": call_counter["count"],
                "unique_returned_object_ids": unique_ids,
                "latencies_ms": [round(r[1], 2) for r in results],
            },
        }


def run_all() -> dict[str, Any]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    targets = [
        "yunet",
        "haar",
        "agevision_onnx",
        "gra_net_compact",
        "expression_v1",
        "duplicate_onnx_x2",
    ]
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "isolated_loads": {},
        "streamlit_cache_probe": {},
    }
    log_lines = [f"Model Loading Profiling Run: {report['timestamp_utc']}"]

    for t in targets:
        print(f"[model_loading_profiler] Probing {t}...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, "--isolated", t],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode == 0:
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            res = json.loads(lines[-1]) if lines else {"raw": proc.stdout[-500:]}
        else:
            res = {"error": proc.stderr.strip()[-800:], "returncode": proc.returncode}
        report["isolated_loads"][t] = res
        log_lines.append(f"[isolated:{t}] {json.dumps(res)}")

    print("[model_loading_profiler] Probing Streamlit cache_resource & AppTest...", flush=True)
    proc = subprocess.run(
        [sys.executable, __file__, "--cache-probe"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode == 0:
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        cache_res = json.loads(lines[-1]) if lines else {"raw": proc.stdout[-500:]}
    else:
        cache_res = {"error": proc.stderr.strip()[-800:], "returncode": proc.returncode}
    report["streamlit_cache_probe"] = cache_res
    log_lines.append(f"[cache_probe] {json.dumps(cache_res)}")

    (LOGS_DIR / "model_loading_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (LOGS_DIR / "model_loading_profile.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--isolated":
        print(json.dumps(_load_one_isolated(sys.argv[2]), ensure_ascii=False))
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--cache-probe":
        print(json.dumps(_probe_streamlit_cache_behavior(), ensure_ascii=False))
        return
    run_all()


if __name__ == "__main__":
    main()
