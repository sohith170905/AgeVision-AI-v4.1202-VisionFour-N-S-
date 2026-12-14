"""Scenario 2: Two simultaneous users uploading images and running AI predictions."""

from __future__ import annotations

import asyncio
import concurrent.futures
from functools import lru_cache
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment_optimization.profiling.memory_profiler import (  # noqa: E402
    PeakMemorySampler,
    get_process_memory_mb,
    get_process_tree_memory_mb,
    terminate_process_tree,
)

def run_streamlit_like_analysis(image_bytes: bytes, include_emotion: bool = True) -> dict:
    """Execute production inference, quality evaluation, and exports matching app.py."""
    from core.config import load_config
    from inference.api_engine import analyze as api_analyze
    from services.exports import csv_bytes, json_bytes, pdf_report, result_rows
    from services.quality import face_quality, image_quality
    from services.uploads import decode_image

    cfg = load_config(REPO_ROOT)
    out = api_analyze(image_bytes, include_emotion=include_emotion)
    img = decode_image(image_bytes, max_bytes=cfg.max_upload_bytes, max_pixels=cfg.max_image_pixels)
    image_quality(img)
    boxes = [
        (f["bbox"]["x"], f["bbox"]["y"], f["bbox"]["width"], f["bbox"]["height"])
        for f in out["faces"]
    ]
    for b in boxes:
        face_quality(img, b)
    emotions = (
        [
            {
                "face_id": i,
                "bbox": boxes[i - 1],
                "emotion": f["expression"]["label"],
                "confidence": f["expression"]["confidence"],
                "probabilities": {t["label"]: t["confidence"] / 100.0 for t in f["expression"]["top3"]},
            }
            for i, f in enumerate(out["faces"], start=1)
            if "expression" in f
        ]
        if include_emotion
        else []
    )
    rows = result_rows(boxes, out["faces"], emotions if include_emotion else None)
    _ = csv_bytes(rows)
    _ = json_bytes(rows)
    _ = pdf_report(rows)
    return {"face_count": out["face_count"], "emotions_count": len(emotions), "truncated": out["truncated"]}


def _run_concurrent_users(user_fixtures: list[str], include_emotion: bool = True) -> dict:
    from inference.api_engine import load_cached_emotion_assets, load_detector, load_engine

    load_detector()
    load_engine("agevision_onnx")
    if include_emotion:
        load_cached_emotion_assets()

    payloads = [(REPO_ROOT / "test_fixtures" / name).read_bytes() for name in user_fixtures]
    n = len(payloads)
    barrier = threading.Barrier(n)
    m_before = get_process_memory_mb()

    def _user_task(idx: int):
        barrier.wait()
        t0 = time.perf_counter()
        out = run_streamlit_like_analysis(payloads[idx], include_emotion=include_emotion)
        return {
            "user": idx,
            "fixture": user_fixtures[idx],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "face_count": out["face_count"],
            "emotions_count": out["emotions_count"],
        }

    wall_t0 = time.perf_counter()
    with PeakMemorySampler(interval_s=0.01) as sampler:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futs = [pool.submit(_user_task, i) for i in range(n)]
            results = [f.result(timeout=120) for f in futs]
    wall_ms = (time.perf_counter() - wall_t0) * 1000.0
    return {
        "results": results,
        "wall_ms": round(wall_ms, 2),
        "mem_before": m_before,
        "mem_after": get_process_memory_mb(),
        "peak_rss_mb": sampler.max_rss_mb,
        "peak_private_mb": sampler.max_private_mb,
    }


def test_two_users_concurrent_upload_and_prediction():
    """Scenario 2a: Two concurrent users analyze single_face.jpg and multi_face.jpg."""
    summary = _run_concurrent_users(["single_face.jpg", "multi_face.jpg"], include_emotion=True)
    assert len(summary["results"]) == 2
    assert summary["results"][0]["face_count"] == 1
    assert summary["results"][1]["face_count"] >= 2


def test_two_users_live_streamlit_server_sessions(tmp_path):
    """Scenario 2b: Real `streamlit run app.py` server with 2 simultaneous WebSocket clients."""
    import websockets
    from streamlit.proto import BackMsg_pb2, ForwardMsg_pb2

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{(tmp_path / 'live_2u.db').as_posix()}"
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

        sessions = asyncio.run(_connect(2))
        assert all(sid is not None and fin for sid, fin in sessions)
        assert len({sid for sid, _ in sessions}) == 2
        tree_mem = get_process_tree_memory_mb(proc.pid)
        assert tree_mem["rss_mb"] > 0
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2.0) as resp:
            assert resp.status == 200
    finally:
        terminate_process_tree(proc)


def test_two_users_concurrent_12mp_and_sqlite_wal(tmp_path):
    """Scenario 2c: Two simultaneous users upload 12 MP (4000x3000) photos and write to WAL SQLite."""
    import io
    from PIL import Image
    from sqlalchemy import create_engine, event, text
    from inference.api_engine import load_cached_emotion_assets, load_detector, load_engine

    load_detector()
    load_engine("agevision_onnx")
    load_cached_emotion_assets()

    with Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg") as src:
        buf = io.BytesIO()
        src.convert("RGB").resize((4000, 3000), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=92)
        payload_12mp = buf.getvalue()

    db_path = tmp_path / "wal_2u.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _wal(conn, _rec):
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    with engine.begin() as conn:
        mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        assert str(mode).lower() == "wal"
        conn.execute(text("CREATE TABLE IF NOT EXISTS log (uid TEXT, faces INTEGER)"))

    barrier = threading.Barrier(2)

    def _task(uid: int):
        barrier.wait()
        out = run_streamlit_like_analysis(payload_12mp, include_emotion=True)
        for j in range(5):
            with engine.begin() as conn:
                conn.execute(text("INSERT INTO log VALUES (:u, :f)"), {"u": f"u{uid}_{j}", "f": out["face_count"]})
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = [f.result(timeout=180) for f in [pool.submit(_task, 0), pool.submit(_task, 1)]]

    assert all(r["face_count"] == 8 and r["emotions_count"] == 8 for r in results)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM log")).scalar() == 10
    engine.dispose()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        raise SystemExit(pytest.main([__file__, "-v", f"--basetemp={td}"]))
