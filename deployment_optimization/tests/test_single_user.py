"""Scenario 1: Single user image upload and AI prediction tests."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import time

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment_optimization.profiling.memory_profiler import (  # noqa: E402
    PeakMemorySampler,
    get_process_memory_mb,
)


def test_single_user_streamlit_single_person_upload_and_predict(tmp_path, monkeypatch):
    """Scenario 1a: One user uploads single_face.jpg via Streamlit AppTest UI and analyzes."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "single_user.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

    image_bytes = (REPO_ROOT / "test_fixtures" / "single_face.jpg").read_bytes()

    with PeakMemorySampler() as sampler:
        t0 = time.perf_counter()
        at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()
        assert not at.exception
        next(b for b in at.button if b.label == "Continue as Guest").click().run()
        next(b for b in at.button if b.label == "Analyze Single →").click().run()

        assert len(at.file_uploader) == 1
        at.file_uploader[0].upload("single_face.jpg", image_bytes, "image/jpeg").run()
        next(b for b in at.button if b.label == "▶ Analyze").click().run()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert not at.exception, f"Exceptions: {[e.value for e in at.exception]}"
    assert any("Face analyzed successfully" in s.value for s in at.success)
    assert len(at.session_state["guest_prediction_history"]) == 1
    assert "_cached_single_bundle" in at.session_state
    assert sampler.max_rss_mb > 0.0
    assert elapsed_ms > 0.0


def test_single_user_streamlit_group_with_emotion(tmp_path, monkeypatch):
    """Scenario 1b: One user uploads multi_face.jpg with emotion enabled in Group Analysis."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "single_user_group.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

    image_bytes = (REPO_ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()
    next(b for b in at.button if b.label == "Continue as Guest").click().run()
    next(b for b in at.button if b.label == "Analyze Group →").click().run()

    at.file_uploader[0].upload("multi_face.jpg", image_bytes, "image/jpeg").run()
    emo_cb = next(c for c in at.checkbox if "expression" in c.label.lower())
    emo_cb.check().run()
    next(b for b in at.button if b.label == "▶ Analyze Group").click().run()

    assert not at.exception, f"Exceptions: {[e.value for e in at.exception]}"
    assert any("analyzed successfully" in s.value for s in at.success)
    bundle = at.session_state["_cached_group_bundle"]
    assert len(bundle["predictions"]) >= 2
    assert len(bundle["emotion_results"]) == len(bundle["predictions"])


def test_single_user_direct_pipeline_agevision_and_emotion():
    """Scenario 1c: Direct inference pipeline verification (AgeVision ONNX + Emotion TTA-5)."""
    from inference.api_engine import analyze

    payload = (REPO_ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()
    m_before = get_process_memory_mb()
    t0 = time.perf_counter()
    with PeakMemorySampler() as sampler:
        res = analyze(payload, include_emotion=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    m_after = get_process_memory_mb()

    assert res["face_count"] >= 2
    assert all("expression" in f for f in res["faces"])
    assert sampler.max_rss_mb >= m_before["rss_mb"]
    assert m_after["rss_mb"] > 0 and elapsed_ms > 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        raise SystemExit(pytest.main([__file__, "-v", f"--basetemp={td}"]))
