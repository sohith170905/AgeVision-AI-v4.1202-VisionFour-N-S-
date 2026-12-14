"""Non-destructive legacy account recovery and claiming service.

Preserves 100% of historical prediction_history records under original legacy
identifiers while enabling authenticated users to link legacy records upon
presenting valid cryptographic verification tokens.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError


TOKEN_PREFIX = "CLAIM-V1"
MIN_CLAIM_SECRET_LENGTH = 32
DEFAULT_CLAIM_TTL_SECONDS = 900  # 15 minutes
_DISALLOWED_PLACEHOLDERS = {
    "agevision_legacy_recovery_salt_2026",
    "changeme",
    "change-me",
    "default",
    "secret",
}


class LegacyClaimError(Exception):
    """Base exception for legacy account claim operations."""


class LegacyClaimConfigError(LegacyClaimError, RuntimeError):
    """Raised when legacy claim secrets are missing or insecurely configured."""


class AccountNotFoundError(LegacyClaimError):
    """Raised when claimant user_id does not exist in app_users."""


class LegacyAccountNotFoundError(LegacyClaimError):
    """Raised when the specified legacy_user_id is not found in historical prediction records."""


class DuplicateClaimError(LegacyClaimError):
    """Raised when the legacy account has already been claimed."""


class InvalidVerificationTokenError(LegacyClaimError):
    """Raised when the provided claim verification token is invalid or tampered with."""


class ClaimNotFoundError(LegacyClaimError):
    """Raised when attempting to revoke or inspect a non-existent claim."""


def _get_claim_secret(secret_key: str | None = None) -> bytes:
    """Return a validated cryptographic claim signing secret or fail closed."""
    candidate = str(secret_key).strip() if secret_key is not None else os.environ.get("AGEVISION_CLAIM_SECRET", "").strip()
    if (
        not candidate
        or len(candidate) < MIN_CLAIM_SECRET_LENGTH
        or candidate.lower() in _DISALLOWED_PLACEHOLDERS
        or candidate.lower().startswith("replace-with")
    ):
        raise LegacyClaimConfigError(
            "AGEVISION_CLAIM_SECRET must be set to a random secret of at least 32 characters before using legacy account claims."
        )
    return hashlib.sha256(candidate.encode("utf-8")).digest()


def ensure_legacy_claims_table(target) -> None:
    """Create legacy_account_claims and token replay tracking tables if missing."""
    def _create_tables(conn):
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
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS ix_legacy_claims_user
            ON legacy_account_claims(claimed_by_user_id, status)
        """))
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS ix_legacy_claims_legacy
            ON legacy_account_claims(legacy_user_id)
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS legacy_claim_token_uses (
                token_hash TEXT PRIMARY KEY,
                legacy_user_id TEXT NOT NULL,
                used_at TEXT NOT NULL
            )
        """))

    if hasattr(target, "begin"):
        with target.begin() as connection:
            _create_tables(connection)
    else:
        _create_tables(target)


def generate_claim_voucher(
    legacy_user_id: str,
    authorized_email: str,
    secret_key: str | None = None,
    *,
    ttl_seconds: int = DEFAULT_CLAIM_TTL_SECONDS,
    now: int | None = None,
) -> str:
    """Generate a time-bounded, single-use HMAC-SHA256 claim voucher token."""
    legacy_id = str(legacy_user_id or "").strip()
    email_clean = str(authorized_email or "").strip().casefold()
    if not legacy_id:
        raise ValueError("legacy_user_id must not be empty.")
    if not email_clean:
        raise ValueError("authorized_email must not be empty.")

    ttl = max(30, min(int(ttl_seconds), 86400))
    issued_at = int(time.time()) if now is None else int(now)
    exp_ts = issued_at + ttl
    nonce = secrets.token_hex(12)
    key = _get_claim_secret(secret_key)
    payload = f"{TOKEN_PREFIX}:{legacy_id}:{email_clean}:{exp_ts}:{nonce}".encode("utf-8")
    signature = hmac.new(key, payload, hashlib.sha256).hexdigest()
    return f"{TOKEN_PREFIX}${legacy_id}${exp_ts}${nonce}${signature}"


def verify_claim_token(
    token: str,
    legacy_user_id: str,
    claimant_email: str,
    secret_key: str | None = None,
    *,
    now: int | None = None,
) -> bool:
    """Verify HMAC signature, subject binding, and expiration (fail-closed if secret missing)."""
    key = _get_claim_secret(secret_key)
    if not isinstance(token, str) or not isinstance(legacy_user_id, str) or not isinstance(claimant_email, str):
        return False

    parts = token.strip().split("$")
    if len(parts) != 5 or parts[0] != TOKEN_PREFIX:
        return False

    prefix, token_legacy_id, exp_text, nonce, expected_sig = parts
    clean_legacy_id = legacy_user_id.strip()
    clean_email = claimant_email.strip().casefold()

    if token_legacy_id != clean_legacy_id or not nonce or len(expected_sig) != 64:
        return False
    try:
        exp_ts = int(exp_text)
    except ValueError:
        return False

    current_ts = int(time.time()) if now is None else int(now)
    if current_ts > exp_ts:
        return False

    payload = f"{prefix}:{clean_legacy_id}:{clean_email}:{exp_ts}:{nonce}".encode("utf-8")
    actual_sig = hmac.new(key, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(actual_sig, expected_sig)


def claim_legacy_account(
    engine,
    claimant_user_id: str,
    legacy_user_id: str,
    verification_token: str,
    audit_notes: str,
    ip_or_agent: str | None = None,
    secret_key: str | None = None,
) -> dict[str, Any]:
    """Execute a secure, non-destructive claim of a legacy user ID.

    Requirements:
    1. Claimant must exist in app_users.
    2. legacy_user_id must exist in prediction_history.
    3. legacy_user_id must not already have an active claim.
    4. verification_token must cryptographically validate against legacy_user_id and claimant's email.
    """
    ensure_legacy_claims_table(engine)
    _get_claim_secret(secret_key)
    clean_claimant_id = str(claimant_user_id or "").strip()
    clean_legacy_id = str(legacy_user_id or "").strip()
    notes = str(audit_notes or "").strip()

    if not clean_claimant_id:
        raise AccountNotFoundError("Claimant user ID is missing.")
    if not clean_legacy_id:
        raise LegacyAccountNotFoundError("Legacy user ID is missing.")
    if not notes:
        raise ValueError("Audit notes must be provided for compliance tracking.")

    with engine.connect() as connection:
        user_row = connection.execute(
            text("SELECT user_id, email, full_name FROM app_users WHERE user_id = :uid"),
            {"uid": clean_claimant_id},
        ).mappings().first()

    if not user_row:
        raise AccountNotFoundError(f"User {clean_claimant_id} is not registered in app_users.")

    claimant_email = user_row["email"]

    # Verify that legacy_user_id exists in prediction_history
    with engine.connect() as connection:
        hist_count = connection.execute(
            text("SELECT COUNT(*) FROM prediction_history WHERE user_id = :lid"),
            {"lid": clean_legacy_id},
        ).scalar_one()

    if hist_count == 0:
        raise LegacyAccountNotFoundError(
            f"No historical prediction records found for legacy user ID {clean_legacy_id}."
        )

    # Check for existing claims on this legacy ID
    with engine.connect() as connection:
        existing_claim = connection.execute(
            text("SELECT claim_id, claimed_by_user_id, status FROM legacy_account_claims WHERE legacy_user_id = :lid"),
            {"lid": clean_legacy_id},
        ).mappings().first()

    if existing_claim:
        if existing_claim["status"] == "verified":
            raise DuplicateClaimError(
                f"Legacy account {clean_legacy_id} is already claimed by user {existing_claim['claimed_by_user_id']}."
            )
        # If previously revoked or pending, we can update or re-verify

    # Verify cryptographic token before consuming it
    if not verify_claim_token(verification_token, clean_legacy_id, claimant_email, secret_key):
        raise InvalidVerificationTokenError(
            "Cryptographic verification token is invalid, expired, or does not match claimant credentials."
        )

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    claim_id = uuid.uuid4().hex

    token_evidence_hash = hashlib.sha256(verification_token.encode("utf-8")).hexdigest()

    try:
        with engine.begin() as connection:
            already_used = connection.execute(
                text("SELECT 1 FROM legacy_claim_token_uses WHERE token_hash = :th"),
                {"th": token_evidence_hash},
            ).first()
            if already_used is not None:
                raise InvalidVerificationTokenError("Cryptographic verification token has already been used.")
            connection.execute(
                text("""
                    INSERT INTO legacy_claim_token_uses (token_hash, legacy_user_id, used_at)
                    VALUES (:th, :lid, :used_at)
                """),
                {"th": token_evidence_hash, "lid": clean_legacy_id, "used_at": now_iso},
            )
            if existing_claim:
                connection.execute(
                    text("""
                        UPDATE legacy_account_claims
                        SET claimed_by_user_id = :cid,
                            verification_method = :method,
                            verification_evidence = :evidence,
                            status = 'verified',
                            claimed_at = :claimed_at,
                            verified_at = :verified_at,
                            ip_or_agent = :ip_or_agent,
                            audit_notes = :notes
                        WHERE legacy_user_id = :lid
                    """),
                    {
                        "cid": clean_claimant_id,
                        "method": "crypto_voucher_hmac_sha256",
                        "evidence": f"sha256:{token_evidence_hash}",
                        "claimed_at": now_iso,
                        "verified_at": now_iso,
                        "ip_or_agent": ip_or_agent or "internal",
                        "notes": notes,
                        "lid": clean_legacy_id,
                    },
                )
            else:
                connection.execute(
                    text("""
                        INSERT INTO legacy_account_claims (
                            claim_id, legacy_user_id, claimed_by_user_id,
                            verification_method, verification_evidence,
                            status, claimed_at, verified_at, ip_or_agent, audit_notes
                        ) VALUES (
                            :claim_id, :legacy_user_id, :claimed_by_user_id,
                            :verification_method, :verification_evidence,
                            'verified', :claimed_at, :verified_at, :ip_or_agent, :audit_notes
                        )
                    """),
                    {
                        "claim_id": claim_id,
                        "legacy_user_id": clean_legacy_id,
                        "claimed_by_user_id": clean_claimant_id,
                        "verification_method": "crypto_voucher_hmac_sha256",
                        "verification_evidence": f"sha256:{token_evidence_hash}",
                        "claimed_at": now_iso,
                        "verified_at": now_iso,
                        "ip_or_agent": ip_or_agent or "internal",
                        "audit_notes": notes,
                    },
                )
    except InvalidVerificationTokenError:
        raise
    except IntegrityError as exc:
        raise InvalidVerificationTokenError("Cryptographic verification token could not be redeemed.") from exc

    return {
        "claim_id": claim_id,
        "legacy_user_id": clean_legacy_id,
        "claimed_by_user_id": clean_claimant_id,
        "claimed_by_email": claimant_email,
        "records_count": hist_count,
        "status": "verified",
        "claimed_at": now_iso,
    }


def revoke_legacy_claim(
    engine,
    claimant_user_id: str,
    legacy_user_id: str,
    audit_notes: str,
) -> bool:
    """Revoke a previously verified claim, safely disconnecting records without modifying prediction_history."""
    clean_claimant_id = str(claimant_user_id or "").strip()
    clean_legacy_id = str(legacy_user_id or "").strip()
    notes = str(audit_notes or "").strip()

    if not clean_claimant_id or not clean_legacy_id:
        raise ValueError("Both claimant_user_id and legacy_user_id are required.")

    ensure_legacy_claims_table(engine)
    with engine.begin() as connection:
        row = connection.execute(
            text("""
                SELECT claim_id, status FROM legacy_account_claims
                WHERE claimed_by_user_id = :cid AND legacy_user_id = :lid
            """),
            {"cid": clean_claimant_id, "lid": clean_legacy_id},
        ).mappings().first()

        if not row:
            raise ClaimNotFoundError(f"No claim found for legacy user {clean_legacy_id} by user {clean_claimant_id}.")

        revocation_note = f"[REVOKED at {datetime.now(timezone.utc).isoformat()}] {notes}"
        connection.execute(
            text("""
                UPDATE legacy_account_claims
                SET status = 'revoked',
                    audit_notes = audit_notes || ' | ' || :revocation_note
                WHERE claimed_by_user_id = :cid AND legacy_user_id = :lid
            """),
            {"cid": clean_claimant_id, "lid": clean_legacy_id, "revocation_note": revocation_note},
        )
    return True


def get_verified_legacy_user_ids(engine, user_id: str) -> list[str]:
    """Return all legacy_user_ids verified and actively linked to the specified user."""
    clean_user_id = str(user_id or "").strip()
    if not clean_user_id:
        return []
    ensure_legacy_claims_table(engine)
    with engine.connect() as connection:
        rows = connection.execute(
            text("""
                SELECT legacy_user_id FROM legacy_account_claims
                WHERE claimed_by_user_id = :uid AND status = 'verified'
            """),
            {"uid": clean_user_id},
        ).scalars().all()
    return list(rows)


def get_claim_audit_trail(
    engine,
    legacy_user_id: str | None = None,
    claimed_by_user_id: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve audit trail records for compliance inspection."""
    ensure_legacy_claims_table(engine)
    query = text("""
        SELECT claim_id, legacy_user_id, claimed_by_user_id,
               verification_method, verification_evidence, status,
               claimed_at, verified_at, ip_or_agent, audit_notes
        FROM legacy_account_claims
        WHERE (:lid IS NULL OR legacy_user_id = :lid)
          AND (:cid IS NULL OR claimed_by_user_id = :cid)
        ORDER BY claimed_at DESC
    """)
    with engine.connect() as connection:
        rows = connection.execute(
            query, {"lid": legacy_user_id or None, "cid": claimed_by_user_id or None}
        ).mappings().all()
    return [dict(row) for row in rows]
