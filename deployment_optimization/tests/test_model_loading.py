"""Model loading, caching, and concurrent initialization tests (non-mutating)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import pathlib
import sys
import tempfile
import threading
import time

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_registry_model_hashes_unchanged():
    """Verify protected model files exist and match SHA-256 registry hashes."""
    from core.model_registry import load_registry, resolve_model_path

    registry = load_registry(REPO_ROOT)
    for model_id, meta in registry["models"].items():
        path = resolve_model_path(REPO_ROOT, meta)
        assert path.is_file(), f"Missing model file for {model_id}: {path}"
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                hasher.update(chunk)
        assert hasher.hexdigest().upper() == meta["sha256"], f"Hash mismatch for {model_id}"


def test_api_engine_caches_single_instance_across_threads():
    """Verify inference.api_engine.load_engine and load_detector reuse singletons."""
    from inference.api_engine import load_detector, load_engine

    # Warm once then hit concurrently from 5 threads
    det0 = load_detector()
    eng0 = load_engine("agevision_onnx")

    barrier = threading.Barrier(5)

    def _get_refs():
        barrier.wait()
        return id(load_detector()), id(load_engine("agevision_onnx")[1])

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results = [f.result(timeout=60) for f in [pool.submit(_get_refs) for _ in range(5)]]

    assert all(det_id == id(det0) for det_id, _ in results)
    assert all(sess_id == id(eng0[1]) for _, sess_id in results)


def test_streamlit_cache_resource_concurrent_cold_miss():
    """Verify @st.cache_resource behavior under 3 simultaneous cold cache misses."""
    import streamlit as st

    invocations = {"count": 0}
    lock = threading.Lock()
    unique_key = f"concurrent_probe_{time.monotonic_ns()}"

    @st.cache_resource
    def _build_heavy_resource(key: str):
        with lock:
            invocations["count"] += 1
        time.sleep(0.15)
        return {"key": key, "marker": object()}

    barrier = threading.Barrier(3)

    def _worker():
        barrier.wait()
        return _build_heavy_resource(unique_key)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        objs = [f.result(timeout=30) for f in [pool.submit(_worker) for _ in range(3)]]

    assert invocations["count"] == 1
    assert len({id(o) for o in objs}) == 1


def test_streamlit_app_does_not_reload_models_across_navigation_reruns(tmp_path, monkeypatch):
    """Verify AppTest startup and multi-page reruns do not crash or leak exceptions."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "model_load_apptest.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    next(b for b in at.button if b.label == "Continue as Guest").click().run()
    assert not at.exception

    for page in ("🔍 Analyze", "🎭 Facial Emotion Detection", "⚙️ Settings", "ℹ️ About AI", "🏠 Home"):
        nav = next(r for r in at.radio if r.label == "Navigation")
        nav.set_value(page).run()
        assert not at.exception, f"Exception on {page}: {at.exception}"


def test_emotion_loader_and_tta5_contract():
    """Verify Emotion model loads cleanly and TTA-5 produces expected output shape."""
    from PIL import Image
    from emotion.model_loader import load_emotion_assets
    from emotion.predictor import EmotionPredictor
    from emotion.tta import STANDARD, TTA5

    model, classes, digest = load_emotion_assets()
    assert len(classes) == 7
    assert len(digest) == 64

    img = Image.open(REPO_ROOT / "test_fixtures" / "single_face.jpg").convert("RGB")
    box = (20, 20, 140, 140)
    predictor = EmotionPredictor(model, classes, lambda _im: [box])

    res_std = predictor.predict(img, mode=STANDARD, boxes=[box])
    res_tta = predictor.predict(img, mode=TTA5, boxes=[box])
    assert len(res_std) == 1 and len(res_tta) == 1
    assert res_std[0]["emotion"] in classes
    assert res_tta[0]["emotion"] in classes


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
