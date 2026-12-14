"""Scenario 4 & 5: Five simultaneous users and repeated concurrent predictions."""

from __future__ import annotations

import concurrent.futures
import gc
import pathlib
import sys
import tempfile
import threading
import time

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment_optimization.profiling.memory_profiler import (  # noqa: E402
    PeakMemorySampler,
    get_process_memory_mb,
)
from deployment_optimization.tests.test_two_users import (  # noqa: E402
    _run_concurrent_users,
    run_streamlit_like_analysis,
)


def test_five_users_concurrent_upload_and_prediction():
    """Scenario 4: Five simultaneous users upload images and run AI predictions."""
    fixtures = [
        "multi_face.jpg",
        "single_face.jpg",
        "multi_face.jpg",
        "single_face.jpg",
        "multi_face.jpg",
    ]
    summary = _run_concurrent_users(fixtures, include_emotion=True)
    results = summary["results"]
    assert len(results) == 5
    for idx, r in enumerate(results):
        expected_min = 2 if fixtures[idx] == "multi_face.jpg" else 1
        assert r["face_count"] >= expected_min
    assert summary["peak_rss_mb"] > 0


def test_multiple_users_repeated_predictions_stability():
    """Scenario 5: Three concurrent users perform 5 repeated predictions each (15 total)."""
    from inference.api_engine import load_cached_emotion_assets, load_detector, load_engine

    load_detector()
    load_engine("agevision_onnx")
    load_cached_emotion_assets()

    payload = (REPO_ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()
    m_start = get_process_memory_mb()
    barrier = threading.Barrier(3)

    def _repeat_worker(uid: int):
        barrier.wait()
        latencies = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = run_streamlit_like_analysis(payload, include_emotion=True)
            assert res["face_count"] >= 2
            latencies.append((time.perf_counter() - t0) * 1000.0)
        return latencies

    with PeakMemorySampler(interval_s=0.02) as sampler:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            all_latencies = [f.result(timeout=180) for f in [pool.submit(_repeat_worker, i) for i in range(3)]]

    m_end = get_process_memory_mb()
    gc.collect()
    m_gc = get_process_memory_mb()

    assert sum(len(x) for x in all_latencies) == 15
    assert sampler.max_rss_mb >= m_start["rss_mb"]
    assert m_end["rss_mb"] > 0 and m_gc["rss_mb"] > 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        raise SystemExit(pytest.main([__file__, "-v", f"--basetemp={td}"]))
