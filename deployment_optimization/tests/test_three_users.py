"""Scenario 3: Three simultaneous users uploading images and running AI predictions."""

from __future__ import annotations

import asyncio
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment_optimization.profiling.memory_profiler import (  # noqa: E402
    get_process_tree_memory_mb,
    terminate_process_tree,
)
from deployment_optimization.tests.test_two_users import _run_concurrent_users  # noqa: E402


def test_three_users_concurrent_upload_and_prediction():
    """Scenario 3a: Three concurrent users run AgeVision ONNX + Emotion TTA-5 simultaneously."""
    summary = _run_concurrent_users(
        ["multi_face.jpg", "single_face.jpg", "multi_face.jpg"],
        include_emotion=True,
    )
    results = summary["results"]
    assert len(results) == 3
    assert results[0]["face_count"] >= 2
    assert results[1]["face_count"] == 1
    assert results[2]["face_count"] >= 2
    assert summary["peak_rss_mb"] >= summary["mem_before"]["rss_mb"]


def test_three_users_live_streamlit_server_sessions(tmp_path):
    """Scenario 3b: Real `streamlit run app.py` server with 3 simultaneous WebSocket sessions."""
    import websockets
    from streamlit.proto import BackMsg_pb2, ForwardMsg_pb2

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{(tmp_path / 'live_3u.db').as_posix()}"
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(REPO_ROOT / "app.py"),
            "--server.address=127.0.0.1", f"--server.port={port}", "--server.headless=true",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ready = False
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        assert ready, "Streamlit server failed to become healthy"

        async def _connect(n: int):
            async def _one(i: int):
                uri = f"ws://127.0.0.1:{port}/_stcore/stream"
                async with websockets.connect(uri, max_size=None) as ws:
                    msg = BackMsg_pb2.BackMsg()
                    msg.rerun_script.query_string = ""
                    await ws.send(msg.SerializeToString())
                    sid = None
                    finished = False
                    t0 = time.perf_counter()
                    while time.perf_counter() - t0 < 20.0:
                        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        if isinstance(raw, bytes):
                            fm = ForwardMsg_pb2.ForwardMsg()
                            fm.ParseFromString(raw)
                            kind = fm.WhichOneof("type")
                            if kind == "new_session":
                                sid = fm.new_session.initialize.session_id
                            elif kind == "script_finished":
                                finished = True
                                break
                    return sid, finished

            return await asyncio.gather(*(_one(i) for i in range(n)))

        sessions = asyncio.run(_connect(3))
        assert all(sid is not None and fin for sid, fin in sessions)
        assert len({sid for sid, _ in sessions}) == 3
        tree_mem = get_process_tree_memory_mb(proc.pid)
        assert tree_mem["rss_mb"] > 0
    finally:
        terminate_process_tree(proc)


def test_constrained_single_vcpu_deployment_simulation(tmp_path):
    """Scenario 3c: Constrained 1-vCPU & single-slot simulation (AGEVISION_CPU_THREADS=1, MAX_CONCURRENT=1)."""
    import json

    script = r'''
import concurrent.futures, ctypes, io, json, os, sys, threading, time
from PIL import Image
if os.name == "nt":
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t(1))
    except Exception:
        pass
sys.path.insert(0, os.getcwd())
from deployment_optimization.profiling.memory_profiler import PeakMemorySampler, get_process_memory_mb
from inference import api_engine

api_engine.load_detector()
api_engine.load_engine("agevision_onnx")
api_engine.load_cached_emotion_assets()

b_single = open("test_fixtures/single_face.jpg", "rb").read()
b_multi = open("test_fixtures/multi_face.jpg", "rb").read()
with Image.open("test_fixtures/multi_face.jpg") as src:
    buf = io.BytesIO()
    src.convert("RGB").resize((4000, 3000), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=92)
    b_12mp = buf.getvalue()

payloads = [b_multi, b_12mp, b_single]
barrier = threading.Barrier(3)
t0 = time.perf_counter()
with PeakMemorySampler(interval_s=0.02) as sampler:
    def _one(idx):
        barrier.wait()
        req_t0 = time.perf_counter()
        res = api_engine.analyze(payloads[idx], include_emotion=True)
        return {"idx": idx, "faces": res["face_count"], "ms": round((time.perf_counter() - req_t0) * 1000.0, 2)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = [f.result(timeout=180) for f in [pool.submit(_one, i) for i in range(3)]]
wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
mem_end = get_process_memory_mb()
print(json.dumps({"wall_ms": wall_ms, "peak_rss_mb": sampler.max_rss_mb, "peak_private_mb": sampler.max_private_mb, "end_rss_mb": mem_end["rss_mb"], "outcomes": outcomes}))
'''
    env = os.environ.copy()
    env["AGEVISION_CPU_THREADS"] = "1"
    env["AGEVISION_MAX_CONCURRENT_INFERENCE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"

    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, f"Constrained 1-vCPU subprocess failed: {proc.stderr[-800:]}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert lines, f"Expected JSON summary line, got: {proc.stdout[-400:]}"
    summary = json.loads(lines[-1])
    assert summary["outcomes"][0]["faces"] >= 2
    assert summary["outcomes"][1]["faces"] == 8
    assert summary["outcomes"][2]["faces"] == 1
    assert summary["peak_rss_mb"] > 0
    (REPO_ROOT / "deployment_optimization" / "logs" / "constrained_1vcpu_result.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        raise SystemExit(pytest.main([__file__, "-v", f"--basetemp={td}"]))
