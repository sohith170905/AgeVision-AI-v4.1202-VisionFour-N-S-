"""FastAPI and api_engine concurrency and error-handling tests."""

from __future__ import annotations

import concurrent.futures
import io
import os
import pathlib
import sys
import threading

import pytest
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_fixture_bytes(name: str = "single_face.jpg") -> bytes:
    path = REPO_ROOT / "test_fixtures" / name
    assert path.is_file(), f"Missing real test fixture: {path}"
    return path.read_bytes()


def test_api_engine_concurrent_yunet_and_emotion_no_crash():
    """5 concurrent threads calling api_engine.analyze(include_emotion=True) must succeed without YuNet heap corruption."""
    from inference import api_engine

    # Ensure emotion model cache helper returns the identical cached object across threads
    img_bytes = _load_fixture_bytes("single_face.jpg")
    # Also prepare a differently sized image so setInputSize() is exercised concurrently at different dimensions
    with Image.open(io.BytesIO(img_bytes)) as src:
        resized_buf = io.BytesIO()
        src.resize((src.width + 64, src.height + 48)).save(resized_buf, format="JPEG")
        alt_bytes = resized_buf.getvalue()

    payloads = [img_bytes if i % 2 == 0 else alt_bytes for i in range(5)]
    barrier = threading.Barrier(5)

    def _run(idx: int):
        barrier.wait()
        res = api_engine.analyze(payloads[idx], include_emotion=True)
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results = [f.result(timeout=120) for f in [pool.submit(_run, i) for i in range(5)]]

    assert len(results) == 5
    for res in results:
        assert res["face_count"] >= 1
        assert "expression" in res["faces"][0]


def test_api_engine_emotion_assets_reused_not_reloaded():
    """Verify load_cached_emotion_assets returns the exact cached Keras model object."""
    from inference.api_engine import load_cached_emotion_assets

    a1 = load_cached_emotion_assets()
    a2 = load_cached_emotion_assets()
    assert a1[0] is a2[0]
    assert a1[2] == a2[2]


def test_fastapi_concurrent_http_analyze_requests(monkeypatch):
    """Verify FastAPI /api/v1/analyze handles concurrent requests concurrently without 500s."""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("AGE_GENDER_API_KEY", "test_concurrency_key_secure_32ch")
    from api.main import app

    client = TestClient(app)
    img_bytes = _load_fixture_bytes("single_face.jpg")
    headers = {"Authorization": "Bearer test_concurrency_key_secure_32ch"}
    barrier = threading.Barrier(4)

    def _post(idx: int):
        barrier.wait()
        return client.post(
            "/api/v1/analyze?include_emotion=false",
            headers=headers,
            files={"image": (f"face_{idx}.jpg", img_bytes, "image/jpeg")},
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        responses = [f.result(timeout=120) for f in [pool.submit(_post, i) for i in range(4)]]

    assert all(r.status_code == 200 for r in responses), [
        (r.status_code, r.text) for r in responses
    ]
    assert all(r.json()["face_count"] >= 1 for r in responses)


def test_api_engine_missing_weights_raises_clean_runtime_error(monkeypatch):
    """Verify missing model checkpoint produces RuntimeError (HTTP 503) cleanly."""
    from inference import api_engine

    monkeypatch.setattr(
        api_engine,
        "REGISTRY",
        {
            "models": {
                "agevision_onnx": {"path": "models/nonexistent_missing_model.onnx", "display_name": "Missing", "version": "0"},
                "gra_net_compact": {"path": "models/nonexistent_missing_model.keras", "display_name": "Missing", "version": "0"},
                "yunet": api_engine.REGISTRY["models"]["yunet"],
            }
        },
    )
    api_engine._load_engine_cached.cache_clear()
    try:
        with pytest.raises(RuntimeError):
            api_engine.load_engine("agevision_onnx")
    finally:
        api_engine._load_engine_cached.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
