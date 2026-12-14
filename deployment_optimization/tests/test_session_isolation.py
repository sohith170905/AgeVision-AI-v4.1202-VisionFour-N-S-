"""Session isolation and shared-state audit tests for AgeVision AI."""

from __future__ import annotations

import concurrent.futures
import json
import pathlib
import sys
import threading
import time
import uuid

import pytest
from sqlalchemy import create_engine, text

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _init_temp_schema(db_path: pathlib.Path):
    """Create the exact SQLite tables used in app.py on an isolated temp file."""
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                user_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                face_index INTEGER NOT NULL,
                gender TEXT NOT NULL,
                gender_confidence REAL NOT NULL,
                estimated_age INTEGER NOT NULL,
                age_group TEXT NOT NULL,
                age_confidence REAL NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'unknown',
                model_version TEXT NOT NULL DEFAULT 'unknown',
                source_type TEXT NOT NULL DEFAULT 'image',
                uncertain INTEGER NOT NULL DEFAULT 0,
                quality_score REAL NOT NULL DEFAULT 100,
                quality_flags TEXT NOT NULL DEFAULT '[]',
                UNIQUE (user_id, analysis_id, face_index)
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS emotion_prediction_history (
                user_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                face_index INTEGER NOT NULL,
                emotion TEXT NOT NULL,
                confidence REAL NOT NULL,
                inference_mode TEXT NOT NULL,
                model_id TEXT NOT NULL,
                UNIQUE (user_id, analysis_id, face_index)
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS user_consent (
                user_id TEXT PRIMARY KEY,
                consent_version TEXT NOT NULL,
                accepted_at TEXT NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id TEXT PRIMARY KEY,
                retention_days INTEGER NOT NULL DEFAULT 0
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS app_users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS legacy_account_claims (
                claim_id TEXT PRIMARY KEY,
                legacy_user_id TEXT NOT NULL UNIQUE,
                claimed_by_user_id TEXT NOT NULL,
                verification_method TEXT NOT NULL,
                verification_evidence TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'verified', 'revoked')),
                claimed_at TEXT NOT NULL,
                verified_at TEXT,
                ip_or_agent TEXT,
                audit_notes TEXT NOT NULL,
                FOREIGN KEY (claimed_by_user_id) REFERENCES app_users(user_id)
            )
        """))
    return engine


def test_streamlit_apptest_session_state_is_isolated(tmp_path, monkeypatch):
    """Verify two AppTest user sessions maintain completely separate st.session_state."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "isolation_apptest.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

    at_a = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60).run()
    at_b = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60).run()

    next(b for b in at_a.button if b.label == "Continue as Guest").click().run()
    next(b for b in at_b.button if b.label == "Continue as Guest").click().run()

    # Mutate User A's session state & page
    at_a.session_state["theme_preference"] = "Light"
    at_a.session_state["guest_prediction_history"] = [{"Analysis ID": "only-user-a", "Face": 1}]
    next(r for r in at_a.radio if r.label == "Navigation").set_value("⚙️ Settings").run()

    # Mutate User B's page independently
    next(r for r in at_b.radio if r.label == "Navigation").set_value("🔍 Analyze").run()

    assert at_a.session_state["theme_preference"] == "Light"
    assert at_b.session_state["theme_preference"] == "Dark"
    assert len(at_a.session_state["guest_prediction_history"]) == 1
    assert len(at_b.session_state["guest_prediction_history"]) == 0
    assert at_a.session_state["navigation_page"] == "⚙️ Settings"
    assert at_b.session_state["navigation_page"] == "🔍 Analyze"


def test_sqlite_concurrent_user_writes_and_scoped_reads(tmp_path):
    """Verify 5 concurrent users writing/reading SQLite prediction_history remain isolated."""
    from services.accounts import authenticate_account, register_account

    db_path = tmp_path / "concurrent_users.db"
    engine = _init_temp_schema(db_path)

    # Register 5 distinct users concurrently (note: PBKDF2 600k iterations per user)
    barrier = threading.Barrier(5)

    def _register_and_write(idx: int):
        barrier.wait()
        email = f"user{idx}@example.com"
        pw = f"Password-Test-{idx:02d}-Secure!"
        acc = register_account(engine, f"User {idx}", email, pw)
        auth = authenticate_account(engine, email, pw)
        assert auth is not None and auth["user_id"] == acc["user_id"]

        for r in range(5):
            aid = uuid.uuid4().hex
            with engine.begin() as conn:
                conn.execute(
                    text("""
                        INSERT INTO prediction_history (
                            user_id, analysis_id, created_at, mode, face_index, gender,
                            gender_confidence, estimated_age, age_group, age_confidence
                        ) VALUES (
                            :uid, :aid, '2026-12-02T12:00:00', 'Single Person', 1,
                            :gender, 95.0, :age, '20-29', 80.0
                        )
                    """),
                    {
                        "uid": acc["user_id"],
                        "aid": aid,
                        "gender": "Female" if idx % 2 else "Male",
                        "age": 20 + idx,
                    },
                )
        return acc["user_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        user_ids = [f.result(timeout=60) for f in [pool.submit(_register_and_write, i) for i in range(5)]]

    assert len(set(user_ids)) == 5
    with engine.connect() as conn:
        for idx, uid in enumerate(user_ids):
            rows = conn.execute(
                text("SELECT estimated_age FROM prediction_history WHERE user_id = :uid"),
                {"uid": uid},
            ).fetchall()
            assert len(rows) == 5
            assert all(row[0] == 20 + idx for row in rows)
    engine.dispose()


def test_live_inference_processor_has_no_cross_session_global():
    """Verify the cross-session LiveInferenceProcessor.latest_instance collision is removed."""
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "latest_instance" not in app_src
    assert "stop_latest" not in app_src
    assert "_session_processor" in app_src
    assert 'if page != "📷 Live Camera":\n    _stop_live_webrtc_worker()' in app_src.replace("\r\n", "\n")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
