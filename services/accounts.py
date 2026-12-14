"""Local email/password accounts for the Streamlit application."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import unicodedata
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
import math
import threading
import time

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError


PBKDF2_ITERATIONS = 600_000
PBKDF2_SCHEME = "pbkdf2_sha256"
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@.]+(?:\.[^\s@.]+)+$")
MAX_PASSWORD_LENGTH = 256
AUTH_FREE_FAILURES = 5
AUTH_BASE_BACKOFF_SECONDS = 2.0
AUTH_MAX_BACKOFF_SECONDS = 60.0
AUTH_WINDOW_SECONDS = 900.0
REG_SOURCE_LIMIT = 15
REG_WINDOW_SECONDS = 900.0


class DuplicateEmailError(ValueError):
    """Raised when an account already uses the normalized email address."""


class AuthenticationRateLimitError(ValueError):
    """Raised when repeated failed authentication attempts require a bounded cooldown."""

    def __init__(self, retry_after: int, message: str | None = None):
        self.retry_after = max(1, int(retry_after))
        super().__init__(
            message or f"Too many failed attempts. Wait {self.retry_after} seconds and try again."
        )


class AuthRateLimiter:
    """Thread-safe bounded multi-layer backoff limiter (in-process single-worker store).

    Enforces per-(source, email), cross-session account-level, per-source velocity,
    and global burst rate limits with bounded memory eviction. For multi-worker or
    multi-replica deployments behind a load balancer, replace this in-process store
    with a shared Redis/database counter to synchronize lockouts across processes.
    """

    def __init__(
        self,
        *,
        free_failures: int = AUTH_FREE_FAILURES,
        base_backoff_s: float = AUTH_BASE_BACKOFF_SECONDS,
        max_backoff_s: float = AUTH_MAX_BACKOFF_SECONDS,
        window_s: float = AUTH_WINDOW_SECONDS,
        account_free_failures: int | None = None,
        source_max_failures: int | None = None,
        global_max_failures: int = 200,
        global_window_s: float = 60.0,
        max_buckets: int = 10_000,
    ):
        self.free_failures = max(1, int(free_failures))
        self.base_backoff_s = max(0.5, float(base_backoff_s))
        self.max_backoff_s = max(self.base_backoff_s, float(max_backoff_s))
        self.window_s = max(60.0, float(window_s))
        self.account_free_failures = (
            max(self.free_failures, int(account_free_failures))
            if account_free_failures is not None
            else max(AUTH_FREE_FAILURES, self.free_failures)
        )
        self.source_max_failures = (
            max(self.free_failures + 2, int(source_max_failures))
            if source_max_failures is not None
            else max(15, self.free_failures * 3)
        )
        self.global_max_failures = max(20, int(global_max_failures))
        self.global_window_s = max(10.0, float(global_window_s))
        self.max_buckets = max(128, int(max_buckets))
        self._lock = threading.Lock()
        self._buckets: dict[str, dict[str, float | int]] = {}
        self._account_buckets: dict[str, dict[str, float | int]] = {}
        self._trusted_sources: dict[str, float] = {}
        self._source_windows: dict[str, deque[float]] = defaultdict(deque)
        self._global_failures: deque[float] = deque()

    @staticmethod
    def _hash_key(prefix: str, value: str) -> str:
        digest = hashlib.sha256(f"{prefix}:{value}".encode("utf-8")).hexdigest()[:32]
        return f"{prefix}:{digest}"

    @staticmethod
    def _evict_oldest_locked(store: dict[str, dict[str, float | int]], max_size: int) -> None:
        if len(store) <= max_size:
            return
        overflow = len(store) - max_size
        oldest = sorted(store.items(), key=lambda kv: float(kv[1].get("last_fail", 0.0)))[:overflow]
        for k, _ in oldest:
            store.pop(k, None)

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_s
        for store in (self._buckets, self._account_buckets):
            stale = [k for k, v in store.items() if float(v.get("last_fail", 0.0)) < cutoff]
            for k in stale:
                store.pop(k, None)
            self._evict_oldest_locked(store, self.max_buckets)
        stale_win = [k for k, dq in self._source_windows.items() if not dq or dq[-1] < cutoff]
        for k in stale_win:
            self._source_windows.pop(k, None)
        if len(self._source_windows) > self.max_buckets:
            overflow = len(self._source_windows) - self.max_buckets
            oldest_win = sorted(
                self._source_windows.items(),
                key=lambda kv: kv[1][-1] if kv[1] else 0.0,
            )[:overflow]
            for k, _ in oldest_win:
                self._source_windows.pop(k, None)
        stale_trusted = [k for k, exp in self._trusted_sources.items() if exp <= now]
        for k in stale_trusted:
            self._trusted_sources.pop(k, None)
        if len(self._trusted_sources) > self.max_buckets:
            overflow = len(self._trusted_sources) - self.max_buckets
            oldest_tr = sorted(self._trusted_sources.items(), key=lambda kv: kv[1])[:overflow]
            for k, _ in oldest_tr:
                self._trusted_sources.pop(k, None)
        g_cutoff = now - self.global_window_s
        while self._global_failures and self._global_failures[0] <= g_cutoff:
            self._global_failures.popleft()

    def _bump_bucket_locked(
        self,
        store: dict[str, dict[str, float | int]],
        key: str,
        *,
        threshold: int,
        ts: float,
        base_backoff: float | None = None,
        max_backoff: float | None = None,
    ) -> int:
        entry = store.get(key)
        if not entry or (ts - float(entry.get("last_fail", 0.0))) > self.window_s:
            entry = {"count": 0, "last_fail": ts, "blocked_until": 0.0}
            store[key] = entry
        entry["count"] = int(entry["count"]) + 1
        entry["last_fail"] = ts
        fails = int(entry["count"])
        cooldown = 0.0
        if fails > threshold:
            exponent = min(10, fails - threshold - 1)
            base_val = self.base_backoff_s if base_backoff is None else base_backoff
            max_val = self.max_backoff_s if max_backoff is None else max_backoff
            cooldown = min(max_val, base_val * (2 ** exponent))
            entry["blocked_until"] = max(float(entry.get("blocked_until", 0.0)), ts + cooldown)
        return int(math.ceil(cooldown)) if cooldown > 0 else 0

    def check_login_allowed(self, *, email: str, source_id: str = "local", now: float | None = None) -> int:
        """Return 0 if allowed, or remaining cooldown seconds if backed off (never permanent lockout)."""
        ts = time.monotonic() if now is None else float(now)
        pair_key = self._hash_key("login", f"{source_id}|{email}")
        acct_key = self._hash_key("acct", email)
        src_key = self._hash_key("lsrc", source_id)
        with self._lock:
            self._prune_locked(ts)
            wait_s = 0
            for k in (pair_key, src_key):
                entry = self._buckets.get(k)
                if entry:
                    blocked_until = float(entry.get("blocked_until", 0.0))
                    if ts < blocked_until:
                        wait_s = max(wait_s, int(math.ceil(blocked_until - ts)))
            # Apply cross-session account-level backoff unless this proven client source recently succeeded
            if float(self._trusted_sources.get(pair_key, 0.0)) <= ts:
                acct_entry = self._account_buckets.get(acct_key)
                if acct_entry:
                    blocked_until = float(acct_entry.get("blocked_until", 0.0))
                    if ts < blocked_until:
                        wait_s = max(wait_s, int(math.ceil(blocked_until - ts)))
            if len(self._global_failures) >= self.global_max_failures and self._global_failures:
                g_wait = int(math.ceil((self._global_failures[0] + self.global_window_s) - ts))
                if g_wait > 0:
                    wait_s = max(wait_s, min(int(self.max_backoff_s), g_wait))
            return wait_s

    def record_login_failure(self, *, email: str, source_id: str = "local", now: float | None = None) -> int:
        ts = time.monotonic() if now is None else float(now)
        pair_key = self._hash_key("login", f"{source_id}|{email}")
        acct_key = self._hash_key("acct", email)
        src_key = self._hash_key("lsrc", source_id)
        with self._lock:
            self._prune_locked(ts)
            cd_pair = self._bump_bucket_locked(
                self._buckets, pair_key, threshold=self.free_failures, ts=ts
            )
            cd_src = self._bump_bucket_locked(
                self._buckets, src_key, threshold=self.source_max_failures, ts=ts
            )
            cd_acct = self._bump_bucket_locked(
                self._account_buckets,
                acct_key,
                threshold=self.account_free_failures,
                ts=ts,
                base_backoff=min(self.max_backoff_s, max(10.0, self.base_backoff_s)),
                max_backoff=min(self.max_backoff_s, 60.0),
            )
            self._global_failures.append(ts)
            while len(self._global_failures) > (self.global_max_failures * 2):
                self._global_failures.popleft()
            self._prune_locked(ts)
            return max(cd_pair, cd_src, cd_acct)

    def record_login_success(self, *, email: str, source_id: str = "local", now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        pair_key = self._hash_key("login", f"{source_id}|{email}")
        acct_key = self._hash_key("acct", email)
        with self._lock:
            self._buckets.pop(pair_key, None)
            self._account_buckets.pop(acct_key, None)
            self._trusted_sources[pair_key] = ts + self.window_s

    def check_and_record_registration(
        self,
        *,
        source_id: str = "local",
        max_attempts: int = REG_SOURCE_LIMIT,
        window_s: float = REG_WINDOW_SECONDS,
        now: float | None = None,
    ) -> int:
        """Limit repeated registration attempts per source and globally to slow bulk enumeration."""
        ts = time.monotonic() if now is None else float(now)
        key = self._hash_key("reg", source_id)
        global_key = "__reg_global__"
        global_cap = max(int(max_attempts) * 4, 60)
        with self._lock:
            self._prune_locked(ts)
            dq_g = self._source_windows[global_key]
            cutoff = ts - window_s
            while dq_g and dq_g[0] <= cutoff:
                dq_g.popleft()
            if len(dq_g) >= global_cap:
                retry_after = max(1, int(math.ceil((dq_g[0] + window_s) - ts)))
                return min(int(self.max_backoff_s), retry_after)
            dq = self._source_windows[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_attempts:
                retry_after = max(1, int(math.ceil((dq[0] + window_s) - ts)))
                return min(int(self.max_backoff_s), retry_after)
            dq.append(ts)
            dq_g.append(ts)
            return 0

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._account_buckets.clear()
            self._trusted_sources.clear()
            self._source_windows.clear()
            self._global_failures.clear()


_GLOBAL_AUTH_LIMITER = AuthRateLimiter()


def get_auth_rate_limiter() -> AuthRateLimiter:
    return _GLOBAL_AUTH_LIMITER


def resolve_trusted_client_ip(
    *,
    peer_ip: str | None,
    headers: dict | None = None,
    trusted_proxies_raw: str | None = None,
) -> str | None:
    """Resolve client IP from XFF/X-Real-IP ONLY when peer_ip matches configured trusted proxies."""
    raw_peer = str(peer_ip or "").strip()
    if raw_peer.startswith("::ffff:"):
        raw_peer = raw_peer[7:]
    try:
        peer_addr = ipaddress.ip_address(raw_peer) if raw_peer else None
    except ValueError:
        peer_addr = None

    raw_cfg = os.getenv("AGEVISION_TRUSTED_PROXIES", "") if trusted_proxies_raw is None else trusted_proxies_raw
    trusted_nets = []
    for entry in str(raw_cfg or "").split(","):
        item = entry.strip()
        if not item:
            continue
        try:
            trusted_nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue

    def _is_trusted(addr_obj) -> bool:
        return any(addr_obj in net for net in trusted_nets)

    if peer_addr is not None and trusted_nets and _is_trusted(peer_addr) and headers:
        norm_hdrs = {str(k).lower(): str(v) for k, v in dict(headers).items()}
        xff_raw = norm_hdrs.get("x-forwarded-for", "")
        if xff_raw:
            hops = [h.strip() for h in xff_raw.split(",") if h.strip()]
            for hop in reversed(hops):
                clean_hop = hop[7:] if hop.startswith("::ffff:") else hop
                try:
                    hop_addr = ipaddress.ip_address(clean_hop)
                except ValueError:
                    break
                if not _is_trusted(hop_addr):
                    return str(hop_addr)
        xri_raw = norm_hdrs.get("x-real-ip", "").strip()
        if xri_raw:
            clean_xri = xri_raw[7:] if xri_raw.startswith("::ffff:") else xri_raw
            try:
                return str(ipaddress.ip_address(clean_xri))
            except ValueError:
                pass
    return str(peer_addr) if peer_addr is not None else None


def normalize_email(email: str) -> str:
    return str(email or "").strip().casefold()


def is_valid_email(email: str) -> bool:
    normalized = normalize_email(email)
    return len(normalized) <= 254 and bool(EMAIL_PATTERN.fullmatch(normalized))


def sanitize_and_validate_full_name(full_name: str) -> str:
    """Normalize and validate user display names while preserving legitimate Unicode characters."""
    normalized = unicodedata.normalize("NFC", str(full_name or "")).strip()
    if not normalized or len(normalized) > 120:
        raise ValueError("Enter a name between 1 and 120 characters.")
    if "<" in normalized or ">" in normalized:
        raise ValueError("Full name cannot contain HTML angle brackets ('<' or '>').")
    for ch in normalized:
        if unicodedata.category(ch) in {"Cc", "Cf"}:
            raise ValueError("Full name contains unsupported control characters.")
    return normalized


def hash_password(password: str) -> str:
    if not isinstance(password, str) or not password or len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError("Password length is invalid.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"{PBKDF2_SCHEME}${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded_hash: str) -> bool:
    if not isinstance(password, str) or not isinstance(encoded_hash, str):
        return False
    try:
        scheme, iteration_text, salt_hex, digest_hex = encoded_hash.split("$", 3)
        iterations = int(iteration_text)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        if (
            scheme != PBKDF2_SCHEME
            or iterations < PBKDF2_ITERATIONS
            or iterations > 2_000_000
            or len(salt) != 16
            or len(expected) != 32
            or len(password) > MAX_PASSWORD_LENGTH
        ):
            return False
    except (TypeError, ValueError):
        return False

    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def register_account(engine, full_name: str, email: str, password: str) -> dict[str, str]:
    name = sanitize_and_validate_full_name(full_name)
    normalized_email = normalize_email(email)
    if not is_valid_email(normalized_email):
        raise ValueError("Enter a valid email address.")
    if not isinstance(password, str) or len(password) < 12 or len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError("Use a password between 12 and 256 characters.")

    account = {
        "user_id": uuid.uuid4().hex,
        "full_name": name,
        "email": normalized_email,
        "password_hash": hash_password(password),
    }
    try:
        with engine.begin() as connection:
            connection.execute(
                text("""
                    INSERT INTO app_users (user_id, full_name, email, password_hash, created_at)
                    VALUES (:user_id, :full_name, :email, :password_hash, :created_at)
                """),
                {**account, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            )
    except IntegrityError as exc:
        raise DuplicateEmailError("An account already exists for this email address.") from exc

    return {key: account[key] for key in ("user_id", "full_name", "email")}


def authenticate_account(
    engine,
    email: str,
    password: str,
    *,
    source_id: str = "local",
    rate_limiter: AuthRateLimiter | None = None,
    enforce_rate_limit: bool = True,
) -> dict[str, str] | None:
    normalized_email = normalize_email(email)
    if not is_valid_email(normalized_email) or not password or len(password) > MAX_PASSWORD_LENGTH:
        return None
    limiter = rate_limiter if rate_limiter is not None else _GLOBAL_AUTH_LIMITER
    if enforce_rate_limit:
        retry_after = limiter.check_login_allowed(email=normalized_email, source_id=source_id)
        if retry_after > 0:
            raise AuthenticationRateLimitError(retry_after)
    with engine.connect() as connection:
        row = connection.execute(
            text("SELECT user_id, full_name, email, password_hash FROM app_users WHERE email=:email"),
            {"email": normalized_email},
        ).mappings().first()
    if not row:
        hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes(16), PBKDF2_ITERATIONS)
        if enforce_rate_limit:
            limiter.record_login_failure(email=normalized_email, source_id=source_id)
        return None
    if not verify_password(password, row["password_hash"]):
        if enforce_rate_limit:
            limiter.record_login_failure(email=normalized_email, source_id=source_id)
        return None
    if enforce_rate_limit:
        limiter.record_login_success(email=normalized_email, source_id=source_id)
    return {key: row[key] for key in ("user_id", "full_name", "email")}
