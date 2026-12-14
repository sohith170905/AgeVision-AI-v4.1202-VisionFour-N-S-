"""Cryptographic session authentication, Origin checks, and rate limiting for internal live endpoints."""
from __future__ import annotations

import base64
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

LIVE_TOKEN_PREFIX = "AVLIVE1"
LIVE_TOKEN_HEADER = "X-AgeVision-Live-Token"
LIVE_TOKEN_TTL_SECONDS = 900  # 15 minutes per token; renewed silently while parent session is active
LIVE_MAX_SESSION_SECONDS = 4 * 3600  # Absolute parent session ceiling (4 hours without UI render)
CLIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,48}$")

_KEY_LOCK = threading.Lock()
_PROCESS_HMAC_KEY: bytes | None = None

_REVOKE_LOCK = threading.Lock()
_REVOKED_SIDS: dict[str, float] = {}  # sid -> expiry unix timestamp

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_LIVE_SESSIONS: dict[str, dict[str, object]] = {}


@dataclass(frozen=True)
class LiveSessionToken:
    """Verified short-lived capability claims bound to one authenticated/guest session."""

    sid: str
    uid: str
    dev: bool
    iat: int
    exp: int
    abs_exp: int = 0


def _get_live_hmac_key() -> bytes:
    """Return signing key from AGEVISION_LIVE_SECRET or a process-local CSPRNG secret."""
    global _PROCESS_HMAC_KEY
    env_secret = os.environ.get("AGEVISION_LIVE_SECRET", "").strip()
    if len(env_secret) >= 32:
        return hashlib.sha256(env_secret.encode("utf-8")).digest()
    with _KEY_LOCK:
        if _PROCESS_HMAC_KEY is None:
            _PROCESS_HMAC_KEY = secrets.token_bytes(32)
        return _PROCESS_HMAC_KEY


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode((text + pad).encode("ascii"))


def _prune_revocations_locked(now: float) -> None:
    if len(_REVOKED_SIDS) > 512:
        expired = [sid for sid, exp in _REVOKED_SIDS.items() if exp <= now]
        for sid in expired:
            _REVOKED_SIDS.pop(sid, None)


def _prune_active_sessions_locked(now: float) -> None:
    if len(_ACTIVE_LIVE_SESSIONS) > 1024:
        expired = [
            sid for sid, meta in _ACTIVE_LIVE_SESSIONS.items()
            if float(meta.get("abs_exp", 0.0)) <= now
        ]
        for sid in expired:
            _ACTIVE_LIVE_SESSIONS.pop(sid, None)
        if len(_ACTIVE_LIVE_SESSIONS) > 2048:
            overflow = len(_ACTIVE_LIVE_SESSIONS) - 2048
            oldest = sorted(_ACTIVE_LIVE_SESSIONS.items(), key=lambda kv: float(kv[1].get("last_seen", 0.0)))[:overflow]
            for sid, _ in oldest:
                _ACTIVE_LIVE_SESSIONS.pop(sid, None)


def revoke_live_session(session_id: str | None) -> None:
    """Immediately revoke live endpoint tokens and active renewal state for a session."""
    sid = str(session_id or "").strip()
    if not sid:
        return
    now = time.time()
    with _REVOKE_LOCK:
        _prune_revocations_locked(now)
        _REVOKED_SIDS[sid] = now + float(LIVE_MAX_SESSION_SECONDS) + 60.0
    with _ACTIVE_LOCK:
        _ACTIVE_LIVE_SESSIONS.pop(sid, None)


def is_session_revoked(session_id: str, *, now: float | None = None) -> bool:
    current = time.time() if now is None else float(now)
    with _REVOKE_LOCK:
        exp = _REVOKED_SIDS.get(session_id)
        if exp is None:
            return False
        if exp <= current:
            _REVOKED_SIDS.pop(session_id, None)
            return False
        return True


def _is_streamlit_session_active(parent_session_id: str | None) -> bool:
    """Return True when no Streamlit Runtime is active (unit test) or parent AppSession is connected."""
    psid = str(parent_session_id or "").strip()
    if not psid:
        return True
    try:
        from streamlit.runtime.runtime import Runtime

        if not Runtime.exists():
            return True
        return bool(Runtime.instance().is_active_session(psid))
    except Exception:
        return False


def _sign_live_claims(
    *,
    sid: str,
    uid: str,
    allow_dev_timing: bool,
    issued_at: int,
    ttl: int,
    abs_exp: int,
) -> tuple[str, LiveSessionToken]:
    exp_ts = min(issued_at + ttl, abs_exp)
    payload = {
        "sid": sid,
        "uid": uid,
        "dev": bool(allow_dev_timing),
        "iat": issued_at,
        "exp": exp_ts,
        "abs_exp": abs_exp,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(_get_live_hmac_key(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    token_str = f"{LIVE_TOKEN_PREFIX}.{payload_b64}.{sig}"
    claims = LiveSessionToken(
        sid=sid,
        uid=uid,
        dev=bool(allow_dev_timing),
        iat=issued_at,
        exp=exp_ts,
        abs_exp=abs_exp,
    )
    return token_str, claims


def issue_live_session_token(
    *,
    session_id: str,
    owner_uid: str,
    allow_dev_timing: bool = False,
    ttl_seconds: int = LIVE_TOKEN_TTL_SECONDS,
    parent_session_id: str | None = None,
    max_session_seconds: int = LIVE_MAX_SESSION_SECONDS,
    now: int | None = None,
) -> str:
    """Issue a signed, short-lived, session-bound token for /_agevision/* endpoints."""
    sid = str(session_id or "").strip()
    uid = str(owner_uid or "").strip()
    if not sid or len(sid) < 8 or not uid:
        raise ValueError("Live session token requires non-empty session_id and owner_uid.")
    issued_at = int(time.time()) if now is None else int(now)
    ttl = max(30, min(int(ttl_seconds), 3600))
    abs_ttl = max(ttl, min(int(max_session_seconds), 86_400))
    abs_exp = issued_at + abs_ttl
    if is_session_revoked(sid, now=float(issued_at)):
        raise ValueError("Cannot issue a live token for a revoked session.")
    with _ACTIVE_LOCK:
        _prune_active_sessions_locked(float(issued_at))
        _ACTIVE_LIVE_SESSIONS[sid] = {
            "owner_uid": uid,
            "parent_session_id": str(parent_session_id or "").strip(),
            "dev": bool(allow_dev_timing),
            "abs_exp": abs_exp,
            "last_seen": float(issued_at),
        }
    token_str, _ = _sign_live_claims(
        sid=sid,
        uid=uid,
        allow_dev_timing=bool(allow_dev_timing),
        issued_at=issued_at,
        ttl=ttl,
        abs_exp=abs_exp,
    )
    return token_str


def verify_live_session_token(token: str | None, *, now: int | None = None) -> LiveSessionToken | None:
    """Verify live endpoint capability token signature, TTL, ceiling, and session revocation."""
    if not isinstance(token, str) or not token:
        return None
    parts = token.strip().split(".")
    if len(parts) != 3 or parts[0] != LIVE_TOKEN_PREFIX:
        return None
    payload_b64, sig_hex = parts[1], parts[2]
    if not payload_b64 or len(sig_hex) != 64:
        return None

    expected_sig = hmac.new(_get_live_hmac_key(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, sig_hex):
        return None

    try:
        data = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    sid = str(data.get("sid") or "").strip()
    uid = str(data.get("uid") or "").strip()
    if not sid or not uid:
        return None
    try:
        iat = int(data.get("iat"))
        exp = int(data.get("exp"))
        abs_exp = int(data.get("abs_exp") if data.get("abs_exp") is not None else exp)
    except (TypeError, ValueError):
        return None

    current = int(time.time()) if now is None else int(now)
    if exp < iat or current > exp or current > abs_exp or iat > current + 60:
        return None
    if is_session_revoked(sid, now=float(current)):
        return None

    return LiveSessionToken(
        sid=sid,
        uid=uid,
        dev=bool(data.get("dev", False)),
        iat=iat,
        exp=exp,
        abs_exp=abs_exp,
    )


def renew_live_session_token(
    token: str | None,
    *,
    ttl_seconds: int = LIVE_TOKEN_TTL_SECONDS,
    now: int | None = None,
) -> tuple[str, LiveSessionToken] | None:
    """Renew a currently valid, unrevoked live token iff its parent session remains active."""
    current = int(time.time()) if now is None else int(now)
    claims = verify_live_session_token(token, now=current)
    if claims is None:
        return None
    with _ACTIVE_LOCK:
        _prune_active_sessions_locked(float(current))
        entry = _ACTIVE_LIVE_SESSIONS.get(claims.sid)
        if not entry:
            return None
        if str(entry.get("owner_uid") or "") != claims.uid:
            return None
        parent_psid = str(entry.get("parent_session_id") or "")
        entry_abs_exp = int(entry.get("abs_exp") or claims.abs_exp)
        entry_dev = bool(entry.get("dev", False))
    if not _is_streamlit_session_active(parent_psid):
        return None
    abs_exp = min(claims.abs_exp, entry_abs_exp)
    if current >= abs_exp:
        return None
    ttl = max(30, min(int(ttl_seconds), 3600))
    if (abs_exp - current) < 5:
        return None
    # Strictly preserve privilege (never escalate dev) and bind back to active session
    allow_dev = bool(claims.dev and entry_dev)
    with _ACTIVE_LOCK:
        if claims.sid in _ACTIVE_LIVE_SESSIONS:
            _ACTIVE_LIVE_SESSIONS[claims.sid]["last_seen"] = float(current)
    return _sign_live_claims(
        sid=claims.sid,
        uid=claims.uid,
        allow_dev_timing=allow_dev,
        issued_at=current,
        ttl=ttl,
        abs_exp=abs_exp,
    )


def validate_client_id(raw_client_id: str | None) -> str:
    """Validate client_id syntax strictly to prevent delimiter injection or oversized keys."""
    cid = str(raw_client_id or "").strip()
    if not CLIENT_ID_PATTERN.fullmatch(cid):
        raise ValueError("Invalid client_id parameter.")
    return cid


def namespace_client_id(session_id: str, client_id: str) -> str:
    """Bind a validated client_id cleanly under the verified session ID namespace."""
    sid_tag = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
    clean_cid = validate_client_id(client_id)
    return f"{sid_tag}_{clean_cid}"


def session_timing_prefix(session_id: str) -> str:
    """Return the exact LiveTimingTracker prefix owning all streams for this session."""
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16] + "_"


def validate_same_origin_request(request) -> tuple[bool, str]:
    """Validate browser Origin/Referer/Sec-Fetch-Site headers against target Host."""
    headers = getattr(request, "headers", {})
    sec_fetch_site = str(headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
        return False, "cross_site_forbidden"

    host_header = str(headers.get("host") or "").strip().lower()
    origin_header = str(headers.get("origin") or "").strip()
    if origin_header:
        if origin_header.lower() == "null":
            return False, "origin_forbidden"
        parsed = urlsplit(origin_header)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False, "origin_forbidden"
        if host_header and parsed.netloc.lower() != host_header:
            return False, "origin_mismatch"

    referer_header = str(headers.get("referer") or "").strip()
    if referer_header and not origin_header:
        parsed_ref = urlsplit(referer_header)
        if parsed_ref.netloc and host_header and parsed_ref.netloc.lower() != host_header:
            return False, "referer_mismatch"

    return True, "ok"


def parse_bounded_int(raw: str | int | None, *, default: int = 0, min_val: int = 0, max_val: int = 2_000_000_000) -> int:
    val = default if raw is None or raw == "" else int(raw)
    if val < min_val or val > max_val:
        raise ValueError("Numeric query parameter out of range.")
    return val


def parse_bounded_float(raw: str | float | None, *, default: float = 0.0, min_val: float = 0.0, max_val: float = 300_000.0) -> float:
    val = default if raw is None or raw == "" else float(raw)
    if not math.isfinite(val) or val < min_val or val > max_val:
        raise ValueError("Floating-point parameter out of range.")
    return val


class SlidingWindowRateLimiter:
    """Thread-safe bounded sliding-window rate limiter for live endpoints & auth failures."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check_and_record(self, key: str, *, max_requests: int, window_seconds: float, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - float(window_seconds)
        with self._lock:
            if len(self._buckets) > 2048:
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] < ts - 300.0]
                for k in stale:
                    self._buckets.pop(k, None)
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                return False
            bucket.append(ts)
            return True

    def is_limited(self, key: str, *, max_requests: int, window_seconds: float, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - float(window_seconds)
        with self._lock:
            bucket = self._buckets.get(key)
            if not bucket:
                return False
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            return len(bucket) >= max_requests


_LIVE_RATE_LIMITER = SlidingWindowRateLimiter()


def get_live_rate_limiter() -> SlidingWindowRateLimiter:
    return _LIVE_RATE_LIMITER
