"""Live Camera per-session isolation and safe shutdown tests."""

from __future__ import annotations

import pathlib
import sys
import threading

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_live_symbols():
    """Verify LiveInferenceProcessor has no shared global mutable state without running Streamlit script side-effects."""
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "latest_instance" not in app_src
    assert "stop_latest" not in app_src
    assert "_session_processor" in app_src
    return app_src


def test_live_camera_navigation_does_not_affect_other_session(tmp_path, monkeypatch):
    """Simulate User A on Live Camera while User B navigates away from Live Camera to Home."""
    from streamlit.testing.v1 import AppTest

    _load_live_symbols()
    db_path = tmp_path / "live_cam_isolation.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

    # Dummy independent worker & processor objects representing User A's active stream
    class _SessionProcessor:
        def __init__(self):
            self.closed = False
            self.stop_event = threading.Event()

        def close(self):
            self.closed = True
            self.stop_event.set()

    class _SessionWorker:
        def __init__(self, proc):
            self.video_processor = proc
            self.stopped = False

        def stop(self):
            self.stopped = True

    class _SessionCtx:
        def __init__(self, worker):
            self._w = worker

        def _get_worker(self):
            return self._w

        def _set_worker(self, val):
            self._w = val

    user_a_proc = _SessionProcessor()
    user_a_worker = _SessionWorker(user_a_proc)
    user_a_ctx = _SessionCtx(user_a_worker)

    at_a = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60).run()
    next(b for b in at_a.button if b.label == "Continue as Guest").click().run()
    next(r for r in at_a.radio if r.label == "Navigation").set_value("📷 Live Camera").run()
    at_a.session_state["age_gender_live_stream"] = user_a_ctx
    at_a.session_state["_age_gender_live_stream_session_processor"] = user_a_proc

    # Now User B runs in an independent AppTest session, enters Live Camera, then leaves to Home
    user_b_proc = _SessionProcessor()
    user_b_worker = _SessionWorker(user_b_proc)
    at_b = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60).run()
    next(b for b in at_b.button if b.label == "Continue as Guest").click().run()
    next(r for r in at_b.radio if r.label == "Navigation").set_value("📷 Live Camera").run()
    at_b.session_state["age_gender_live_stream"] = _SessionCtx(user_b_worker)
    at_b.session_state["_age_gender_live_stream_session_processor"] = user_b_proc

    # User B navigates away from Live Camera -> Home
    next(r for r in at_b.radio if r.label == "Navigation").set_value("🏠 Home").run()
    assert not at_b.exception

    # User B's own processor & worker were stopped cleanly
    assert user_b_proc.closed is True
    assert user_b_worker.stopped is True

    # CRITICAL ASSERTION: User A's active stream processor & worker remain untouched and running!
    assert user_a_proc.closed is False
    assert user_a_proc.stop_event.is_set() is False
    assert user_a_worker.stopped is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
