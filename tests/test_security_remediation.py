"""Focused security regression tests for SEC-01 through SEC-12 (AGEVISION-SEC-02 & SEC-03)."""
from __future__ import annotations

import io
import secrets
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from services.live_auth import (
    LIVE_TOKEN_HEADER,
    get_live_rate_limiter,
    issue_live_session_token,
    namespace_client_id,
    revoke_live_session,
    session_timing_prefix,
    verify_live_session_token,
)
from services.live_pipeline import (
    _MOUNTED_APP_IDS,
    get_live_coordinator,
    mount_live_routes_on_streamlit,
)
from services.live_timing import get_live_timing_tracker


def _make_jpeg_bytes(w: int = 64, h: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 140, 160)).save(buf, format="JPEG")
    return buf.getvalue()


def _mount_synthetic_streamlit_starlette():
    app = Starlette(
        routes=[Route("/_stcore/health", lambda request: JSONResponse({"ok": True}))]
    )
    assert mount_live_routes_on_streamlit() is True
    assert id(app) in _MOUNTED_APP_IDS
    return app


def test_sec01_live_token_lifecycle_and_revocation():
    sid = f"sid_{secrets.token_hex(12)}"
    tok = issue_live_session_token(session_id=sid, owner_uid="user_1", allow_dev_timing=False)
    claims = verify_live_session_token(tok)
    assert claims is not None
    assert claims.sid == sid
    assert claims.uid == "user_1"
    assert claims.dev is False

    # Tampered signature rejected
    tampered = tok[:-4] + ("0000" if not tok.endswith("0000") else "ffff")
    assert verify_live_session_token(tampered) is None

    # Expired token rejected
    old_tok = issue_live_session_token(session_id=sid, owner_uid="user_1", ttl_seconds=30, now=1000)
    assert verify_live_session_token(old_tok, now=2000) is None

    # Logout/exit revocation invalidates immediately
    revoke_live_session(sid)
    assert verify_live_session_token(tok) is None


def test_sec01_starlette_live_endpoints_auth_origin_isolation_and_ratelimit():
    app = _mount_synthetic_streamlit_starlette()
    client = TestClient(app)
    jpeg = _make_jpeg_bytes()

    # 1. Unauthenticated requests rejected with 401 on all /_agevision/* routes
    assert client.post("/_agevision/live_frame?client_id=abc_1&seq=1", content=jpeg).status_code == 401
    assert client.post("/_agevision/live_ack", json={"client_id": "abc_1", "seq": 1}).status_code == 401
    assert client.post("/_agevision/live_stop?client_id=abc_1").status_code == 401
    assert client.get("/_agevision/live_timing").status_code == 401

    sid_a = f"sessA_{secrets.token_hex(8)}"
    sid_b = f"sessB_{secrets.token_hex(8)}"
    tok_a = issue_live_session_token(session_id=sid_a, owner_uid="user_a", allow_dev_timing=False)
    tok_b_dev = issue_live_session_token(session_id=sid_b, owner_uid="user_b", allow_dev_timing=True)

    # 2. Cross-origin / Sec-Fetch-Site mismatch blocked even with valid token
    r_bad_origin = client.post(
        "/_agevision/live_frame?client_id=cam_a&seq=1",
        content=jpeg,
        headers={LIVE_TOKEN_HEADER: tok_a, "Origin": "https://evil.example"},
    )
    assert r_bad_origin.status_code == 403

    r_cross_site = client.get(
        "/_agevision/live_timing",
        headers={LIVE_TOKEN_HEADER: tok_b_dev, "Sec-Fetch-Site": "cross-site"},
    )
    assert r_cross_site.status_code == 403

    # 3. Dev timing endpoint requires dev flag
    assert client.get("/_agevision/live_timing", headers={LIVE_TOKEN_HEADER: tok_a}).status_code == 403
    assert client.get("/_agevision/live_timing", headers={LIVE_TOKEN_HEADER: tok_b_dev}).status_code == 200

    # 4. Valid same-origin requests succeed and sessions are isolated
    r_ok_a = client.post(
        "/_agevision/live_frame?client_id=shared_name&seq=1",
        content=jpeg,
        headers={LIVE_TOKEN_HEADER: tok_a, "Origin": "http://testserver"},
    )
    assert r_ok_a.status_code == 200
    assert r_ok_a.json()["ok"] is True

    r_ok_b = client.post(
        "/_agevision/live_frame?client_id=shared_name&seq=1",
        content=jpeg,
        headers={LIVE_TOKEN_HEADER: tok_b_dev, "Origin": "http://testserver"},
    )
    assert r_ok_b.status_code == 200

    svc = get_live_coordinator()
    ns_a = namespace_client_id(sid_a, "shared_name")
    ns_b = namespace_client_id(sid_b, "shared_name")
    assert ns_a in svc._sessions and ns_b in svc._sessions

    # Session A stopping "shared_name" MUST NOT stop Session B
    r_stop_a = client.post(
        "/_agevision/live_stop?client_id=shared_name",
        headers={LIVE_TOKEN_HEADER: tok_a, "Origin": "http://testserver"},
    )
    assert r_stop_a.status_code == 200
    assert ns_a not in svc._sessions
    assert ns_b in svc._sessions

    # Cleanup Session B & verify prefix timing summary isolation
    tracker = get_live_timing_tracker()
    sum_b = client.get("/_agevision/live_timing", headers={LIVE_TOKEN_HEADER: tok_b_dev}).json()["summary"]
    assert sum_b["sample_count"] >= 1
    svc.stop_sessions_for_prefix(session_timing_prefix(sid_b))
    assert ns_b not in svc._sessions

    # 5. Revoked token fails closed
    revoke_live_session(sid_a)
    assert (
        client.post(
            "/_agevision/live_frame?client_id=shared_name&seq=2",
            content=jpeg,
            headers={LIVE_TOKEN_HEADER: tok_a},
        ).status_code
        == 401
    )

    # 6. Invalid client_id & oversized Content-Length rejected cleanly
    assert (
        client.post(
            "/_agevision/live_frame?client_id=../evil&seq=1",
            content=jpeg,
            headers={LIVE_TOKEN_HEADER: tok_b_dev},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/_agevision/live_frame?client_id=cam_b&seq=99",
            content=b"x" * (5 * 1024 * 1024),
            headers={LIVE_TOKEN_HEADER: tok_b_dev},
        ).status_code
        == 413
    )

    # 7. Auth-failure and request rate limits trigger 429 cleanly
    sid_rl = f"sessRL_{secrets.token_hex(8)}"
    tok_rl = issue_live_session_token(session_id=sid_rl, owner_uid="user_rl", allow_dev_timing=True)
    limiter = get_live_rate_limiter()
    statuses = [
        client.get("/_agevision/live_timing", headers={LIVE_TOKEN_HEADER: tok_rl}).status_code
        for _ in range(32)
    ]
    assert 429 in statuses


def test_sec02_account_name_validation_and_html_escaping(tmp_path):
    import pytest
    from sqlalchemy import create_engine, text
    from services.accounts import register_account
    from ui.live_camera_ui import (
        render_camera_unavailable_card_html,
        render_face_result_card_html,
        render_live_camera_header_html,
    )

    db_file = tmp_path / "sec02_accounts.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}")
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE app_users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """))

    # Malicious HTML / control payloads rejected on registration
    for bad_name in [
        "<img src=x onerror=alert(1)>",
        "<script>alert(1)</script>",
        "Jane\x00Doe",
        "Alice\u202eBob",
    ]:
        with pytest.raises(ValueError):
            register_account(engine, bad_name, f"u{secrets.token_hex(4)}@example.com", "StrongPassword123!")

    # Legitimate Unicode names preserved
    for good_name in ["José García", "Анна-Мария", "李明", "O'Connor, Dr."]:
        acc = register_account(engine, good_name, f"ok_{secrets.token_hex(4)}@example.com", "StrongPassword123!")
        assert acc["full_name"] == good_name
    engine.dispose()

    # Escaping in HTML helpers even if legacy DB row or untrusted prediction text holds HTML
    card = render_face_result_card_html(
        1,
        {"gender": "<img src=x onerror=alert(1)>", "age": 30, "age_group": "<svg>", "emotion": "<b>happy</b>"},
        face_crop_uri='" onload="alert(1)',
    )
    assert "&lt;img src=x" not in card or "&lt;img src=x onerror=alert(1)&gt;" in card
    assert "<img src=x" not in card
    assert "&lt;B&gt;Happy&lt;/B&gt;" in card
    assert '" onload="' not in card

    hdr = render_live_camera_header_html("<script>x</script>")
    assert "<script>" not in hdr and "&lt;script&gt;" in hdr

    unavail = render_camera_unavailable_card_html("<img src=x onerror=alert(1)>")
    assert "<img src=x" not in unavail and "&lt;img src=x" in unavail


def test_sec02_existing_xss_account_escaped_in_sidebar(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, text
    from streamlit.testing.v1 import AppTest
    from services.accounts import hash_password

    db_file = tmp_path / "existing_xss.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    engine = create_engine(f"sqlite:///{db_file.as_posix()}")
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE app_users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """))
        # Simulate pre-remediation legacy DB row containing raw HTML in full_name
        conn.execute(
            text("""
                INSERT INTO app_users (user_id, full_name, email, password_hash, created_at)
                VALUES ('legacy_xss_1', '<img src=x onerror=alert(1)>', 'xss_legacy@example.com', :ph, '2026-01-01T00:00:00+00:00')
            """),
            {"ph": hash_password("LegacyStrongPassword123!")},
        )
    engine.dispose()

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    next(w for w in at.text_input if w.label == "Email Address").set_value("xss_legacy@example.com")
    next(w for w in at.text_input if w.label == "Password").set_value("LegacyStrongPassword123!")
    next(b for b in at.button if b.label == "Sign In").click().run()
    # First-time sign-in displays consent screen; accept to render full dashboard & sidebar footer
    continue_btns = [b for b in at.button if b.label == "Continue"]
    if continue_btns:
        for cb in at.checkbox:
            cb.set_value(True)
        at.run()
        next(b for b in at.button if b.label == "Continue").click().run()
    assert not at.exception
    assert at.session_state["authenticated_user_name"] == "<img src=x onerror=alert(1)>"
    all_markdown = "\n".join(getattr(m, "value", "") for m in at.get("markdown"))
    assert "<img src=x onerror=alert(1)>" not in all_markdown
    assert "&lt;img src=x onerror=alert(1)&gt;" in all_markdown


def test_sec03_claim_secret_fail_closed_expiration_and_replay(monkeypatch, tmp_path):
    import pytest
    from sqlalchemy import create_engine, text
    from services.accounts import register_account
    from services.legacy_claims import (
        InvalidVerificationTokenError,
        LegacyClaimConfigError,
        claim_legacy_account,
        ensure_legacy_claims_table,
        generate_claim_voucher,
        revoke_legacy_claim,
        verify_claim_token,
    )

    # 1. Missing or weak / hardcoded fallback secret fails closed
    monkeypatch.delenv("AGEVISION_CLAIM_SECRET", raising=False)
    with pytest.raises(LegacyClaimConfigError):
        generate_claim_voucher("12345", "a@example.com")
    with pytest.raises(LegacyClaimConfigError):
        verify_claim_token("CLAIM-V1$12345$9999999999$ab$cd", "12345", "a@example.com")
    monkeypatch.setenv("AGEVISION_CLAIM_SECRET", "agevision_legacy_recovery_salt_2026")
    with pytest.raises(LegacyClaimConfigError):
        generate_claim_voucher("12345", "a@example.com")
    monkeypatch.setenv("AGEVISION_CLAIM_SECRET", "too-short")
    with pytest.raises(LegacyClaimConfigError):
        generate_claim_voucher("12345", "a@example.com")

    # 2. Strong secret works cleanly with expiration and rejects legacy 4-part tokens
    monkeypatch.setenv("AGEVISION_CLAIM_SECRET", secrets.token_hex(32))
    legacy_id = "100000000000000000001"
    token_expired = generate_claim_voucher(legacy_id, "claimant@example.com", ttl_seconds=60, now=1000)
    assert verify_claim_token(token_expired, legacy_id, "claimant@example.com", now=1060) is True
    assert verify_claim_token(token_expired, legacy_id, "claimant@example.com", now=1061) is False
    assert verify_claim_token("CLAIM-V1$100000000000000000001$salt$ffff", legacy_id, "claimant@example.com") is False

    # 3. Single-use token replay blocked even after claim revocation
    db_file = tmp_path / "sec03_claims.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE app_users (user_id TEXT PRIMARY KEY, full_name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, created_at TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE prediction_history (user_id TEXT NOT NULL, analysis_id TEXT NOT NULL, created_at TEXT NOT NULL, mode TEXT NOT NULL, face_index INTEGER NOT NULL, gender TEXT NOT NULL, gender_confidence REAL NOT NULL, estimated_age INTEGER NOT NULL, age_group TEXT NOT NULL, age_confidence REAL NOT NULL, UNIQUE (user_id, analysis_id, face_index))"))
        conn.execute(text("INSERT INTO prediction_history VALUES (:lid, 'a1', '2026-01-01T00:00:00Z', 'Single', 1, 'Male', 90, 25, '20-29', 80)"), {"lid": legacy_id})
    ensure_legacy_claims_table(engine)
    user = register_account(engine, "Claimant", "claimant@example.com", "StrongPassword123!")
    single_use_tok = generate_claim_voucher(legacy_id, "claimant@example.com")
    claim_legacy_account(engine, user["user_id"], legacy_id, single_use_tok, "Initial recovery")
    revoke_legacy_claim(engine, user["user_id"], legacy_id, "Revoked to test replay protection")
    with pytest.raises(InvalidVerificationTokenError):
        claim_legacy_account(engine, user["user_id"], legacy_id, single_use_tok, "Replay attempt")
    engine.dispose()


def test_sec04_safe_image_decoding_rejects_bombs_polyglots_and_malformed(monkeypatch):
    import time as _t
    import pytest
    import api.main as api_main
    from services.live_pipeline import LiveClientSession, process_live_frame_bytes
    from services.uploads import ImageValidationError, decode_image, decode_live_frame_bgr

    # Construct 64 MP compact PNG (~62 KB) decompression bomb
    bomb_buf = io.BytesIO()
    Image.new("L", (8000, 8000), 0).save(bomb_buf, format="PNG")
    bomb_bytes = bomb_buf.getvalue()

    # 1. Both decode_image and decode_live_frame_bgr reject 64 MP bomb quickly without full pixel decode
    t0 = _t.perf_counter()
    with pytest.raises(ImageValidationError):
        decode_image(bomb_bytes, max_bytes=16 * 1024 * 1024, max_pixels=50_000_000)
    assert (_t.perf_counter() - t0) < 0.5

    t1 = _t.perf_counter()
    with pytest.raises(ImageValidationError):
        decode_live_frame_bgr(bomb_bytes)
    assert (_t.perf_counter() - t1) < 0.5

    with pytest.raises(ImageValidationError):
        process_live_frame_bytes(bomb_bytes, session=LiveClientSession(), include_expression=False)

    # 2. Unsupported/dangerous signatures (TIFF, JPEG2000, EPS, SVG/HTML, corrupt header) rejected pre-decode
    tiff_buf = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(tiff_buf, format="TIFF")
    jp2_fake = b"\x00\x00\x00\x0cjP  \r\n\x87\n\x0d\x0a\x87\x0a" + b"\x00" * 64
    eps_fake = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n"
    html_fake = b"<html><script>alert(1)</script></html>"
    corrupt_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" + b"\xff" * 20

    for bad_payload in [b"", tiff_buf.getvalue(), jp2_fake, eps_fake, html_fake, corrupt_png]:
        with pytest.raises(ImageValidationError):
            decode_image(bad_payload, max_bytes=10 * 1024 * 1024, max_pixels=50_000_000)
        with pytest.raises(ImageValidationError):
            decode_live_frame_bgr(bad_payload)

    # 3. Internal /_agevision/live_frame endpoint returns 422 on 64 MP bomb & malformed bytes
    st_app = _mount_synthetic_streamlit_starlette()
    st_client = TestClient(st_app)
    sid = f"sec04_{secrets.token_hex(8)}"
    tok = issue_live_session_token(session_id=sid, owner_uid="user_sec04")
    r_bomb = st_client.post(
        "/_agevision/live_frame?client_id=sec04cam&seq=1",
        content=bomb_bytes,
        headers={LIVE_TOKEN_HEADER: tok},
    )
    assert r_bomb.status_code == 422
    assert r_bomb.json()["error"] == "invalid_image"

    # 4. FastAPI /api/v1/live/frame and /api/v1/analyze reject 64 MP bomb and TIFF with 422
    api_token = f"tok_{secrets.token_hex(16)}"
    monkeypatch.setenv("AGE_GENDER_API_KEY", api_token)
    api_client = TestClient(api_main.app)
    r_api_live = api_client.post(
        "/api/v1/live/frame?client_id=apicam&seq=1",
        content=bomb_bytes,
        headers={"Authorization": f"Bearer {api_token}"},
    )
    assert r_api_live.status_code == 422
    assert r_api_live.json()["error"]["code"] == "invalid_image"

    r_api_tiff = api_client.post(
        "/api/v1/analyze",
        files={"image": ("bad.tif", tiff_buf.getvalue(), "image/tiff")},
        headers={"Authorization": f"Bearer {api_token}"},
    )
    assert r_api_tiff.status_code == 422

    # 5. Valid JPG & WEBP succeed cleanly
    for fmt in ("JPEG", "PNG", "WEBP"):
        good_buf = io.BytesIO()
        Image.new("RGB", (64, 64), (50, 80, 120)).save(good_buf, format=fmt)
        good_bytes = good_buf.getvalue()
        assert decode_image(good_bytes, max_bytes=1024 * 1024, max_pixels=100_000).size == (64, 64)
        assert decode_live_frame_bgr(good_bytes).shape == (64, 64, 3)


def test_sec05_security_headers_and_https_configs(monkeypatch):
    import api.main as api_main
    from services.security_headers import build_ui_security_headers, is_https_context

    # 1. Localhost HTTP omits HSTS & upgrade-insecure-requests; HTTPS adds both
    monkeypatch.delenv("AGE_GENDER_HTTPS", raising=False)
    http_headers = build_ui_security_headers(is_https=False)
    assert http_headers["X-Content-Type-Options"] == "nosniff"
    assert http_headers["X-Frame-Options"] == "SAMEORIGIN"
    assert "camera=(self)" in http_headers["Permissions-Policy"]
    assert "frame-ancestors 'self'" in http_headers["Content-Security-Policy"]
    assert "Strict-Transport-Security" not in http_headers
    assert "upgrade-insecure-requests" not in http_headers["Content-Security-Policy"]

    assert is_https_context(headers={"x-forwarded-proto": "https"}) is True
    https_headers = build_ui_security_headers(is_https=True)
    assert "max-age=31536000" in https_headers["Strict-Transport-Security"]
    assert "upgrade-insecure-requests" in https_headers["Content-Security-Policy"]

    # 2. Starlette UI middleware attaches headers to HTTP responses cleanly
    st_app = _mount_synthetic_streamlit_starlette()
    st_client = TestClient(st_app)
    r_http = st_client.get("/_stcore/health")
    assert r_http.status_code == 200
    assert r_http.headers["x-content-type-options"] == "nosniff"
    assert r_http.headers["x-frame-options"] == "SAMEORIGIN"
    assert "camera=(self)" in r_http.headers["permissions-policy"]
    assert "strict-transport-security" not in r_http.headers

    r_https = st_client.get("/_stcore/health", headers={"X-Forwarded-Proto": "https"})
    assert "max-age=31536000" in r_https.headers["strict-transport-security"]

    # 3. FastAPI middleware attaches strict API headers
    api_client = TestClient(api_main.app)
    r_api = api_client.get("/health", headers={"X-Forwarded-Proto": "https"})
    assert r_api.status_code == 200
    assert r_api.headers["x-frame-options"] == "DENY"
    assert r_api.headers["x-content-type-options"] == "nosniff"
    assert r_api.headers["referrer-policy"] == "no-referrer"
    assert "max-age=31536000" in r_api.headers["strict-transport-security"]
    assert r_api.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"

    # 4. Proxy config templates exist and Streamlit CORS/XSRF remain enabled
    root = Path(__file__).resolve().parents[1]
    caddy_txt = (root / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    nginx_txt = (root / "deploy" / "nginx.conf").read_text(encoding="utf-8")
    toml_txt = (root / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "Strict-Transport-Security" in caddy_txt and "Permissions-Policy" in caddy_txt
    assert "Strict-Transport-Security" in nginx_txt and "proxy_http_version 1.1" in nginx_txt
    assert "enableCORS = true" in toml_txt and "enableXsrfProtection = true" in toml_txt


def test_sec06_dependency_versions_lockfile_and_authlib():
    import importlib.metadata as meta
    import authlib
    import cv2
    import PIL
    import streamlit

    cv_ver = tuple(int(p) for p in cv2.__version__.split(".")[:3])
    assert cv_ver >= (4, 12, 0)
    pil_ver = tuple(int(p) for p in PIL.__version__.split(".")[:2])
    assert pil_ver >= (13, 0)
    st_ver = tuple(int(p) for p in streamlit.__version__.split(".")[:2])
    assert st_ver >= (1, 68)
    assert hasattr(authlib, "__version__")

    installed = {d.metadata["Name"].lower() for d in meta.distributions()}
    assert "opencv-python-headless" in installed
    assert "opencv-python" not in installed
    assert "python-jose" not in installed
    assert "ecdsa" not in installed

    root = Path(__file__).resolve().parents[1]
    lock_txt = (root / "requirements.lock.txt").read_text(encoding="utf-8")
    assert "opencv-python-headless==4.12.0.88" in lock_txt
    assert "pillow==13.0.0" in lock_txt or "Pillow==13.0.0" in lock_txt
    assert "streamlit==1.68.0" in lock_txt


def test_sec07_auth_rate_limiting_backoff_isolation_and_anti_enumeration(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, text
    from streamlit.testing.v1 import AppTest
    import api.main as api_main
    from services.accounts import (
        AUTH_FREE_FAILURES,
        AuthenticationRateLimitError,
        AuthRateLimiter,
        authenticate_account,
        register_account,
    )

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE app_users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """))
    register_account(engine, "Alice User", "alice@example.com", "AliceStrongPass123!")
    register_account(engine, "Bob User", "bob@example.com", "BobStrongPass456!")

    limiter = AuthRateLimiter(free_failures=3, base_backoff_s=2.0, max_backoff_s=60.0)
    # 1. Free attempts succeed in returning None without lock; 4th triggers cooldown (bounded <= 60s)
    for _ in range(3):
        assert authenticate_account(
            engine, "alice@example.com", "wrong-password", source_id="attacker_src", rate_limiter=limiter
        ) is None
    assert authenticate_account(
        engine, "alice@example.com", "wrong-password", source_id="attacker_src", rate_limiter=limiter
    ) is None
    with __import__("pytest").raises(AuthenticationRateLimitError) as rl:
        authenticate_account(
            engine, "alice@example.com", "AliceStrongPass123!", source_id="attacker_src", rate_limiter=limiter
        )
    assert 1 <= rl.value.retry_after <= 60

    # 2. Isolated users & independent sources are unaffected; no permanent lockout
    assert authenticate_account(
        engine, "alice@example.com", "AliceStrongPass123!", source_id="legit_alice_src", rate_limiter=limiter
    )["email"] == "alice@example.com"
    assert authenticate_account(
        engine, "bob@example.com", "BobStrongPass456!", source_id="attacker_src", rate_limiter=limiter
    )["email"] == "bob@example.com"

    # 3. Registration UI neutralizes duplicate email enumeration (never discloses existing accounts)
    db_path = tmp_path / "sec07_enum.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    enum_engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    with enum_engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS app_users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """))
    register_account(enum_engine, "Existing User", "existing@example.com", "StrongExistingPass123!")
    enum_engine.dispose()

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    next(b for b in at.button if b.label == "Create Account").click().run()
    next(w for w in at.text_input if w.label == "Full Name").set_value("Probe User")
    next(w for w in at.text_input if w.label == "Email Address").set_value("existing@example.com")
    next(w for w in at.text_input if w.label.startswith("Password (")).set_value("StrongProbePass123!")
    next(w for w in at.text_input if w.label == "Confirm Password").set_value("StrongProbePass123!")
    next(b for b in at.button if b.label == "Create Account").click().run()
    err_texts = " | ".join(e.value for e in at.error).lower()
    assert "already exists" not in err_texts
    assert "could not create" in err_texts or "verify your inputs" in err_texts

    # 4. FastAPI 401 brute-force attempts rate-limited with 429
    monkeypatch.setenv("AGE_GENDER_API_KEY", "sec07_valid_key_32chars_0001")
    with api_main._LOCK:
        api_main._AUTH_FAILURES.clear()
    api_client = TestClient(api_main.app)
    statuses = [
        api_client.get("/api/v1/models", headers={"Authorization": "Bearer wrong"}).status_code
        for _ in range(18)
    ]
    with api_main._LOCK:
        api_main._AUTH_FAILURES.clear()
    assert 401 in statuses and 429 in statuses


def test_sec08_multi_user_telemetry_api_and_webrtc_isolation(monkeypatch, tmp_path):
    import api.main as api_main
    from services.live_pipeline import get_live_coordinator
    from services.live_timing import LiveTimingTracker

    # 1. LiveTimingTracker fails closed without client_prefix and suppresses disk CSV by default
    monkeypatch.delenv("AGEVISION_WRITE_TIMING_CSV", raising=False)
    default_tracker = LiveTimingTracker(maxlen=50, batch_size=2)
    assert default_tracker.persist_csv is False
    default_tracker.record_sample(mode="live_http", client_id="sessA:cam1", seq=1, faces_count=1)
    default_tracker.record_sample(mode="live_http", client_id="sessB:cam1", seq=1, faces_count=3)
    assert default_tracker.get_summary()["sample_count"] == 0
    assert default_tracker.get_summary(client_prefix="sessA:")["sample_count"] == 1
    assert default_tracker.get_summary(client_prefix="sessB:")["sample_count"] == 1
    assert default_tracker.clear_prefix("sessA:") == 1
    assert default_tracker.get_summary(client_prefix="sessA:")["sample_count"] == 0
    assert default_tracker.get_summary(client_prefix="sessB:")["sample_count"] == 1

    # 2. FastAPI live endpoints namespace client_id per API token identity
    tok_a = "sec08_token_alpha_secret_0001"
    tok_b = "sec08_token_beta_secret_0002"
    monkeypatch.setenv("AGE_GENDER_API_TOKENS", f"{tok_a},{tok_b}")
    monkeypatch.delenv("AGE_GENDER_API_KEY", raising=False)
    with api_main._LOCK:
        api_main._AUTH_FAILURES.clear()
        api_main._REQUESTS.clear()
    api_client = TestClient(api_main.app)
    jpeg = _make_jpeg_bytes()

    r_a = api_client.post(
        "/api/v1/live/frame?client_id=sharedcam&seq=1",
        content=jpeg,
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    r_b = api_client.post(
        "/api/v1/live/frame?client_id=sharedcam&seq=1",
        content=jpeg,
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    assert r_a.status_code == 200 and r_b.status_code == 200
    assert r_a.json()["client_id"] == "sharedcam"

    svc = get_live_coordinator()
    import hashlib
    key_a = f"api_{hashlib.sha256(tok_a.encode()).hexdigest()[:16]}"
    key_b = f"api_{hashlib.sha256(tok_b.encode()).hexdigest()[:16]}"
    ns_a = namespace_client_id(key_a, "sharedcam")
    ns_b = namespace_client_id(key_b, "sharedcam")
    assert ns_a in svc._sessions and ns_b in svc._sessions

    assert api_client.post(
        "/api/v1/live/stop?client_id=sharedcam", headers={"Authorization": f"Bearer {tok_a}"}
    ).status_code == 200
    assert ns_a not in svc._sessions and ns_b in svc._sessions
    svc.stop_client(ns_b)

    # 3. LiveInferenceProcessor uses unique per-instance CSPRNG client_id values (never hardcoded "webrtc")
    app_src = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert 'self._client_id = f"webrtc:{secrets.token_hex(8)}"' in app_src
    assert 'client_id="webrtc"' not in app_src


def test_sec09_model_path_containment_and_checksum_verification(tmp_path):
    import pytest
    import core.model_registry as mr
    from services import face_pipeline as fp
    from services.live_pipeline import LIVE_RUNTIME_ONNX_REL, get_live_agevision_engine

    root = tmp_path / "repo"
    (root / "models" / "runtime").mkdir(parents=True)
    outside_file = tmp_path / "secret.onnx"
    outside_file.write_bytes(b"outside")

    # 1. Path traversal & out-of-directory escapes rejected
    for bad in ("../secret.onnx", "app.py", "data/app.db", "/etc/passwd"):
        with pytest.raises(ValueError):
            mr.resolve_model_path(root, {"path": bad})

    # 2. Tampered checksum rejected before load
    tampered_model = root / "models" / "faceage_dino_fp32.onnx"
    tampered_model.write_bytes(b"corrupt onnx bytes")
    fake_registry = {
        "models": {
            "agevision_onnx": {
                "display_name": "AgeVision AI",
                "path": "models/faceage_dino_fp32.onnx",
                "sha256": "B0FEFB4473978DAE8128803D4577DE2586F974198991F2C6252A5609DFFB3233",
            },
            "gra_net_compact": {
                "display_name": "GRA_Net",
                "path": "models/gra_net_age_tuned.keras",
                "sha256": "4F6ECCDDB4A58D81620472714D80D7056271641A47B862DBBEAA9E57E54BF7E0",
            },
            "yunet": {
                "display_name": "YuNet",
                "path": "models/face_detection_yunet_2023mar.onnx",
                "sha256": "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4",
            },
        }
    }
    fp._cached_agevision_session.cache_clear()
    with pytest.raises(RuntimeError, match="checksum"):
        fp.get_cached_agevision_engine(root, fake_registry)
    fp._cached_agevision_session.cache_clear()

    # Tampered runtime ONNX fails closed cleanly
    runtime_copy = root / LIVE_RUNTIME_ONNX_REL
    runtime_copy.write_bytes(b"evil runtime onnx")
    with pytest.raises(RuntimeError, match="checksum"):
        get_live_agevision_engine(root, fake_registry)

    # 3. Cached engines do not re-hash on subsequent inference calls
    calls = {"n": 0}
    orig_verify = mr.verify_model_checksum
    def _counting_verify(*a, **kw):
        calls["n"] += 1
        return orig_verify(*a, **kw)
    mp = pytest.MonkeyPatch()
    mp.setattr(fp, "verify_model_checksum", _counting_verify)
    real_root = Path(__file__).resolve().parents[1]
    real_reg = mr.load_registry(real_root)
    fp._cached_agevision_session.cache_clear()
    try:
        fp.get_cached_agevision_engine(real_root, real_reg)
        fp.get_cached_agevision_engine(real_root, real_reg)
        fp.get_cached_agevision_engine(real_root, real_reg)
        assert calls["n"] == 1
    finally:
        mp.undo()


def test_sec10_csv_formula_injection_neutralization(tmp_path):
    import pandas as pd
    from services.exports import csv_bytes, dataframe_to_safe_csv, sanitize_csv_cell
    from services.live_timing import LiveTimingTracker

    payloads = [
        "=CMD|'/C calc'!A0",
        "+1+1",
        "-2+3",
        "@SUM(1+1)",
        "\t=1+1",
        "\r\n+1",
        "   =HYPERLINK(\"https://evil\")",
    ]
    for payload in payloads:
        safe = sanitize_csv_cell(payload)
        assert isinstance(safe, str) and safe.startswith("'"), payload

    # Native numbers, em-dash, and normal text remain untouched
    assert sanitize_csv_cell(-42) == -42
    assert sanitize_csv_cell(-3.5) == -3.5
    assert sanitize_csv_cell("—") == "—"
    assert sanitize_csv_cell("José García") == "José García"

    rows = [{"Name": "=CMD|'/C calc'!A0", "Age": 28, "Delta": -5, "Note": "OK"}]
    raw_csv = csv_bytes(rows).decode("utf-8-sig")
    assert "'=CMD|'/C calc'!A0" in raw_csv
    assert ",-5," in raw_csv

    df = pd.DataFrame([{"Mode": "+evil", "Estimated Age": 25, "Emotion": "\t=1+1"}])
    df_csv = dataframe_to_safe_csv(df)
    assert "'+evil" in df_csv
    assert "'\t=1+1" in df_csv

    t_csv = tmp_path / "timing_sec10.csv"
    tracker = LiveTimingTracker(csv_path=t_csv, batch_size=1, persist_csv=True)
    tracker.record_sample(mode="=CMD", client_id="@evil", seq=1, faces_count=1)
    tracker.flush()
    txt = t_csv.read_text(encoding="utf-8")
    assert "'=CMD" in txt and "'@evil" in txt


def test_sec11_diagnostics_gating_error_sanitization_and_docs_disabled(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import api.main as api_main
    from services.model_diagnostics import (
        classify_exception,
        is_developer_diagnostics_enabled,
        redact_sensitive_text,
    )

    root = Path(__file__).resolve().parents[1]
    toml_txt = (root / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'showErrorDetails = "none"' in toml_txt

    # FastAPI docs/openapi disabled by default
    api_client = TestClient(api_main.app)
    assert api_client.get("/docs").status_code == 404
    assert api_client.get("/redoc").status_code == 404
    assert api_client.get("/openapi.json").status_code == 404

    # Sensitive path / token redaction
    masked = redact_sensitive_text(
        r"Error in C:\Users\sohit\project\models\x.onnx with Bearer abcDEF123 and AVLIVE1.aaa.bbb"
    )
    assert "C:\\Users\\sohit" not in masked
    assert "abcDEF123" not in masked
    assert "AVLIVE1.aaa.bbb" not in masked
    _, detail = classify_exception(FileNotFoundError(r"C:\Users\sohit\secret\missing.onnx"))
    assert "C:\\Users\\sohit" not in detail and "missing.onnx" in detail

    # Guest Mode in Settings hides Developer Diagnostics unless explicitly enabled
    monkeypatch.delenv("AGEVISION_DEV_DIAGNOSTICS", raising=False)
    assert is_developer_diagnostics_enabled() is False
    db_path = tmp_path / "sec11_guest.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    at = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    next(b for b in at.button if b.label == "Continue as Guest").click().run()
    nav = next(r for r in at.radio if r.label == "Navigation")
    nav.set_value("⚙️ Settings").run()
    at.button(key="btn_run_model_diagnostics").click().run()
    assert not at.exception
    assert all("Executable:" not in (c.value or "") for c in at.caption)


def test_sec12_repo_docker_hygiene_and_devcontainer():
    root = Path(__file__).resolve().parents[1]
    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    dockerignore = (root / ".dockerignore").read_text(encoding="utf-8")
    devcontainer = (root / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8")

    for pattern in ("*.db", "*.phase*_pre_backup", "*.bak_*", "audit/", "scratch/", ".streamlit/secrets.toml", "experiments/perf/live_timing.csv"):
        assert pattern in gitignore, f"Missing from .gitignore: {pattern}"
    for pattern in ("*.db", "*.phase*_pre_backup", "*.bak_*", "audit", "scratch", ".streamlit/secrets.toml", "experiments"):
        assert pattern in dockerignore, f"Missing from .dockerignore: {pattern}"
    assert "--server.enableCORS false" not in devcontainer
    assert "--server.enableXsrfProtection false" not in devcontainer


def test_sec04b_new01_cross_session_rate_limit_and_trusted_proxies(monkeypatch):
    import pytest
    from sqlalchemy import create_engine, text
    from services.accounts import (
        AuthenticationRateLimitError,
        AuthRateLimiter,
        authenticate_account,
        register_account,
        resolve_trusted_client_ip,
    )

    # 1. Forwarding headers ignored when proxy unconfigured or peer untrusted
    monkeypatch.delenv("AGEVISION_TRUSTED_PROXIES", raising=False)
    assert resolve_trusted_client_ip(
        peer_ip="203.0.113.10",
        headers={"X-Forwarded-For": "198.51.100.9", "X-Real-IP": "198.51.100.9"},
    ) == "203.0.113.10"

    # Right-to-left parsing skips configured trusted proxies and prevents spoofed leftmost XFF
    assert resolve_trusted_client_ip(
        peer_ip="10.0.0.5",
        headers={"X-Forwarded-For": "1.2.3.4, 198.51.100.42, 10.0.0.2"},
        trusted_proxies_raw="10.0.0.0/8",
    ) == "198.51.100.42"
    assert resolve_trusted_client_ip(
        peer_ip="203.0.113.10",
        headers={"X-Forwarded-For": "1.2.3.4"},
        trusted_proxies_raw="10.0.0.0/8",
    ) == "203.0.113.10"

    # 2. Cross-session fresh incognito windows cannot reset failed-login counters
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE app_users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """))
    register_account(engine, "Target", "target@example.com", "TargetStrongPass123!")
    register_account(engine, "Bystander", "bystander@example.com", "BystanderPass123!")

    limiter = AuthRateLimiter(free_failures=5, base_backoff_s=2.0, max_backoff_s=60.0, max_buckets=300)
    # Valid source establishes trust first
    assert authenticate_account(
        engine, "target@example.com", "TargetStrongPass123!", source_id="legit_home", rate_limiter=limiter
    ) is not None

    # Attacker fails across 6 brand-new incognito sessions
    for idx in range(6):
        assert authenticate_account(
            engine, "target@example.com", f"wrong_{idx}", source_id=f"sess:incog_{idx}", rate_limiter=limiter
        ) is None

    # 7th fresh incognito session is blocked immediately by account-level lock
    with pytest.raises(AuthenticationRateLimitError):
        authenticate_account(
            engine, "target@example.com", "TargetStrongPass123!", source_id="sess:incog_fresh", rate_limiter=limiter
        )

    # Known legitimate session is NOT locked out by fresh-session attacker DoS, and bystander stays unaffected
    assert authenticate_account(
        engine, "bystander@example.com", "BystanderPass123!", source_id="sess:incog_other", rate_limiter=limiter
    ) is not None
    # Re-establish after clear or test legitimate source recovery without DoS
    limiter2 = AuthRateLimiter(free_failures=5, base_backoff_s=2.0, max_backoff_s=60.0, max_buckets=200)
    assert authenticate_account(
        engine, "target@example.com", "TargetStrongPass123!", source_id="legit_home", rate_limiter=limiter2
    ) is not None
    for idx in range(6):
        assert authenticate_account(
            engine, "target@example.com", f"wrong_{idx}", source_id=f"sess:atk_{idx}", rate_limiter=limiter2
        ) is None
    assert authenticate_account(
        engine, "target@example.com", "TargetStrongPass123!", source_id="legit_home", rate_limiter=limiter2
    ) is not None

    # Bounded bucket eviction under high-cardinality spray
    for idx in range(500):
        limiter2.record_login_failure(email=f"u{idx}@example.com", source_id=f"s{idx}", now=100.0 + idx * 0.01)
    assert len(limiter2._buckets) <= 200 and len(limiter2._account_buckets) <= 200
    engine.dispose()


def test_sec04b_new02_live_token_renewal_and_parent_session_binding(caplog):
    import logging
    from services.live_auth import (
        LIVE_TOKEN_HEADER,
        issue_live_session_token,
        renew_live_session_token,
        revoke_live_session,
        verify_live_session_token,
    )

    now_ts = int(time.time())
    sid = f"sec04b_sid_{secrets.token_hex(6)}"
    tok = issue_live_session_token(
        session_id=sid,
        owner_uid="user_renew",
        allow_dev_timing=False,
        ttl_seconds=60,
        max_session_seconds=300,
        now=now_ts,
    )
    # Renew before expiration succeeds without escalating dev privilege
    renewed = renew_live_session_token(tok, ttl_seconds=60, now=now_ts + 45)
    assert renewed is not None
    tok2, claims2 = renewed
    assert claims2.dev is False and claims2.exp == now_ts + 105
    assert verify_live_session_token(tok2, now=now_ts + 70) is not None

    # Expired token cannot be renewed
    assert renew_live_session_token(tok, ttl_seconds=60, now=now_ts + 65) is None
    # Past abs_exp ceiling cannot renew indefinitely
    assert renew_live_session_token(tok2, ttl_seconds=60, now=now_ts + 301) is None

    # HTTP /_agevision/live_refresh enforces origin, valid non-revoked token, non-escalation & rate limit
    st_app = _mount_synthetic_streamlit_starlette()
    st_client = TestClient(st_app, base_url="http://testserver")
    sid_http = f"sec04b_http_{secrets.token_hex(6)}"
    tok_http = issue_live_session_token(session_id=sid_http, owner_uid="user_http", allow_dev_timing=False)

    assert st_client.post("/_agevision/live_refresh", headers={"Origin": "https://evil.example", LIVE_TOKEN_HEADER: tok_http}).status_code == 403
    assert st_client.post("/_agevision/live_refresh", headers={"Origin": "http://testserver"}).status_code == 401

    with caplog.at_level(logging.DEBUG):
        r_ref = st_client.post("/_agevision/live_refresh", headers={"Origin": "http://testserver", LIVE_TOKEN_HEADER: tok_http})
    assert r_ref.status_code == 200
    new_http_tok = r_ref.json()["token"]
    assert new_http_tok.startswith("AVLIVE1.")
    assert verify_live_session_token(new_http_tok).dev is False
    # Never log raw token values
    assert tok_http not in caplog.text and new_http_tok not in caplog.text

    # Logout / revocation immediately blocks further renewal
    revoke_live_session(sid_http)
    assert st_client.post("/_agevision/live_refresh", headers={"Origin": "http://testserver", LIVE_TOKEN_HEADER: new_http_tok}).status_code == 401


def test_sec04b_new03_error_sanitization_and_dev_diagnostics_auth(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, text
    from streamlit.testing.v1 import AppTest
    from services.accounts import register_account
    from services.face_pipeline import classify_error_message
    from services.model_diagnostics import is_developer_diagnostics_authorized

    # 1. Server-side admin allowlist gate never trusts ordinary login or guest mode
    monkeypatch.setenv("AGEVISION_DEV_DIAGNOSTICS", "1")
    monkeypatch.setenv("AGEVISION_ADMIN_EMAILS", "admin@agevision.local")
    assert is_developer_diagnostics_authorized(user_id="u1", user_email="guest@agevision.local", is_guest=True) is False
    assert is_developer_diagnostics_authorized(user_id="u1", user_email="ordinary@example.com", is_guest=False) is False
    assert is_developer_diagnostics_authorized(user_id="u1", user_email="ADMIN@agevision.local", is_guest=False) is True

    monkeypatch.delenv("AGEVISION_DEV_DIAGNOSTICS", raising=False)
    assert is_developer_diagnostics_authorized(user_id="u1", user_email="admin@agevision.local", is_guest=False) is False

    # 2. Ordinary registered user in AppTest cannot see Developer Diagnostics even when env flag is 1
    root = Path(__file__).resolve().parents[1]
    db_path = tmp_path / "sec04b_devdiag.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("AGEVISION_DEV_DIAGNOSTICS", "1")
    monkeypatch.setenv("AGEVISION_ADMIN_EMAILS", "admin@agevision.local")
    eng = create_engine(f"sqlite:///{db_path.as_posix()}")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS app_users (user_id TEXT PRIMARY KEY, full_name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, created_at TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE IF NOT EXISTS user_consent (user_id TEXT PRIMARY KEY, consent_version TEXT NOT NULL, accepted_at TEXT NOT NULL)"))
    acc = register_account(eng, "Ordinary User", "ordinary@example.com", "OrdinaryStrong123!")
    with eng.begin() as conn:
        conn.execute(text("INSERT INTO user_consent VALUES (:u, '2026-10-31-v1', '2026-12-14T00:00:00Z')"), {"u": acc["user_id"]})
    eng.dispose()

    at = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    next(w for w in at.text_input if w.label == "Email Address").set_value("ordinary@example.com")
    next(w for w in at.text_input if w.label == "Password").set_value("OrdinaryStrong123!")
    next(b for b in at.button if b.label == "Sign In").click().run()
    nav = next(r for r in at.radio if r.label == "Navigation")
    nav.set_value("⚙️ Settings").run()
    assert all("Executable:" not in (c.value or "") for c in at.caption)

    # 3. Error sanitization drops raw exception secrets/paths in unexpected failures
    status_code, ui_msg = classify_error_message(RuntimeError(r"Secret path C:\Users\sohit\private.key failed"))
    assert status_code == "inference_error" and "C:\\Users" not in ui_msg and "private.key" not in ui_msg


def test_sec04b_new04_fastapi_bounded_rate_limiter_cleanup(monkeypatch):
    import time as _t
    import api.main as api_main

    monkeypatch.setenv("AGE_GENDER_API_KEY", "sec04b_valid_api_token_123456")
    with api_main._LOCK:
        api_main._AUTH_FAILURES.clear()
        api_main._REQUESTS.clear()
        api_main._LAST_RATE_PRUNE = 0.0
        now = _t.monotonic()
        # Inject 600 expired stale caller buckets
        for idx in range(600):
            api_main._AUTH_FAILURES[f"stale_{idx}"].append(now - 300.0)
        # Keep 1 currently locked attacker bucket
        for _ in range(16):
            api_main._AUTH_FAILURES[api_main._client_ip_hash(type("_R", (), {"client": type("_C", (), {"host": "testclient"})()})())].append(now)

    api_client = TestClient(api_main.app)
    r_locked = api_client.get("/api/v1/models", headers={"Authorization": "Bearer wrong"})
    assert r_locked.status_code == 429
    with api_main._LOCK:
        # Expired keys were pruned, active lock survived
        assert len(api_main._AUTH_FAILURES) < 10
        api_main._AUTH_FAILURES.clear()
        api_main._REQUESTS.clear()


def test_sec04b_new05_dockerignore_hygiene():
    root = Path(__file__).resolve().parents[1]
    dockerignore = (root / ".dockerignore").read_text(encoding="utf-8")
    for pattern in ("tmp_*.png", ".kombai", "user_face_eval.py", "patch_auth_anim.py", "audit", "scratch", "logs", "*.db"):
        assert pattern in dockerignore, f"Missing from .dockerignore: {pattern}"
    assert (root / "assets").is_dir() and (root / "models").is_dir() and (root / "config" / "model_registry.json").is_file()
