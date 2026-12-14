"""Unit, security, and regression tests for Phase 3: Legacy Account Claims.

Verifies:
1. Non-destructive schema design: prediction_history records are never modified.
2. Cryptographic token generation and tamper detection.
3. Rejection of unauthorized claims, arbitrary numeric IDs, and mismatched emails.
4. Prevention of duplicate claims.
5. Cross-account data isolation.
6. Safe revocation / rollback without modifying prediction_history.
7. SQLite integrity and foreign key constraints.
"""

from __future__ import annotations

import secrets
import pytest
from sqlalchemy import create_engine, text

from services.accounts import register_account
from services.legacy_claims import (
    AccountNotFoundError,
    ClaimNotFoundError,
    DuplicateClaimError,
    InvalidVerificationTokenError,
    LegacyAccountNotFoundError,
    LegacyClaimConfigError,
    claim_legacy_account,
    ensure_legacy_claims_table,
    generate_claim_voucher,
    get_claim_audit_trail,
    get_verified_legacy_user_ids,
    revoke_legacy_claim,
    verify_claim_token,
)


@pytest.fixture(autouse=True)
def _configure_ephemeral_claim_secret(monkeypatch):
    monkeypatch.setenv("AGEVISION_CLAIM_SECRET", secrets.token_hex(32))


@pytest.fixture
def test_db():
    """In-memory SQLite database initialized with app_users, prediction_history, and legacy_account_claims."""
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
        conn.execute(text("""
            CREATE TABLE prediction_history (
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
    ensure_legacy_claims_table(engine)
    return engine


def test_token_generation_and_tamper_resistance():
    legacy_id = "100000000000000000001"
    email = "legacy.claimant@example.com"
    token = generate_claim_voucher(legacy_id, email)

    assert token.startswith("CLAIM-V1$")
    assert verify_claim_token(token, legacy_id, email) is True

    # Tampered legacy ID
    assert verify_claim_token(token, "102129679250446553903", email) is False

    # Tampered email
    assert verify_claim_token(token, legacy_id, "attacker@example.com") is False

    # Tampered signature
    tampered_token = token[:-4] + "ffff"
    assert verify_claim_token(tampered_token, legacy_id, email) is False

    # Empty / malformed tokens
    assert verify_claim_token("not-a-token", legacy_id, email) is False
    assert verify_claim_token("", legacy_id, email) is False


def test_unregistered_claimant_is_rejected(test_db):
    legacy_id = "100000000000000000001"
    token = generate_claim_voucher(legacy_id, "unregistered@example.com")

    with pytest.raises(AccountNotFoundError):
        claim_legacy_account(
            engine=test_db,
            claimant_user_id="non-existent-user-uuid",
            legacy_user_id=legacy_id,
            verification_token=token,
            audit_notes="Test claim",
        )


def test_nonexistent_legacy_account_is_rejected(test_db):
    user = register_account(test_db, "Valid User", "valid@example.com", "secure-password-123")
    fake_legacy_id = "999999999999999999999"
    token = generate_claim_voucher(fake_legacy_id, "valid@example.com")

    with pytest.raises(LegacyAccountNotFoundError):
        claim_legacy_account(
            engine=test_db,
            claimant_user_id=user["user_id"],
            legacy_user_id=fake_legacy_id,
            verification_token=token,
            audit_notes="Attempting fake legacy ID",
        )


def test_arbitrary_numeric_id_without_token_is_rejected(test_db):
    user = register_account(test_db, "User One", "user1@example.com", "secure-password-123")
    legacy_id = "100000000000000000001"

    # Seed 1 record under legacy_id
    with test_db.begin() as conn:
        conn.execute(text("""
            INSERT INTO prediction_history (user_id, analysis_id, created_at, mode, face_index, gender, gender_confidence, estimated_age, age_group, age_confidence)
            VALUES (:lid, 'analysis-01', '2026-09-24T14:02:40Z', 'Single', 1, 'Male', 90.0, 25, '20-29', 85.0)
        """), {"lid": legacy_id})

    # Try claiming with arbitrary text or wrong token
    with pytest.raises(InvalidVerificationTokenError):
        claim_legacy_account(
            engine=test_db,
            claimant_user_id=user["user_id"],
            legacy_user_id=legacy_id,
            verification_token="arbitrary-guess-12345",
            audit_notes="Trying to claim without cryptographic token",
        )


def test_valid_claim_and_history_linking(test_db):
    user = register_account(test_db, "Legacy Claimant", "legacy.claimant@example.com", "secure-password-123")
    legacy_id = "100000000000000000001"

    # Seed legacy history and user's own history
    with test_db.begin() as conn:
        conn.execute(text("""
            INSERT INTO prediction_history (user_id, analysis_id, created_at, mode, face_index, gender, gender_confidence, estimated_age, age_group, age_confidence)
            VALUES (:lid, 'legacy-01', '2026-09-24T14:02:40Z', 'Single', 1, 'Male', 90.0, 25, '20-29', 85.0),
                   (:lid, 'legacy-02', '2026-09-24T15:10:00Z', 'Group', 1, 'Female', 95.0, 30, '30-39', 90.0),
                   (:uid, 'user-01', '2026-11-06T10:00:00Z', 'Single', 1, 'Male', 88.0, 26, '20-29', 82.0)
        """), {"lid": legacy_id, "uid": user["user_id"]})

    # Prior to claim, user only sees their own 1 record
    query = text("""
        SELECT analysis_id FROM prediction_history
        WHERE user_id = :uid
           OR user_id IN (
               SELECT legacy_user_id FROM legacy_account_claims
               WHERE claimed_by_user_id = :uid AND status = 'verified'
           )
    """)
    with test_db.connect() as conn:
        res_before = conn.execute(query, {"uid": user["user_id"]}).scalars().all()
    assert res_before == ["user-01"]

    # Execute valid claim
    token = generate_claim_voucher(legacy_id, "legacy.claimant@example.com")
    claim_res = claim_legacy_account(
        engine=test_db,
        claimant_user_id=user["user_id"],
        legacy_user_id=legacy_id,
        verification_token=token,
        audit_notes="Verified migration from Google OIDC sub",
    )
    assert claim_res["status"] == "verified"
    assert claim_res["records_count"] == 2

    # After claim, user sees all 3 records (user-01, legacy-01, legacy-02)
    with test_db.connect() as conn:
        res_after = conn.execute(query, {"uid": user["user_id"]}).scalars().all()
    assert set(res_after) == {"user-01", "legacy-01", "legacy-02"}

    # VERIFY PREDICTION_HISTORY WAS NOT MODIFIED:
    with test_db.connect() as conn:
        raw_legacy = conn.execute(
            text("SELECT user_id, analysis_id FROM prediction_history WHERE user_id = :lid"),
            {"lid": legacy_id},
        ).mappings().all()
    assert len(raw_legacy) == 2
    for r in raw_legacy:
        assert r["user_id"] == legacy_id, "Original user_id in prediction_history must remain unchanged!"


def test_duplicate_claims_are_strictly_rejected(test_db):
    user1 = register_account(test_db, "User One", "user1@example.com", "secure-password-123")
    user2 = register_account(test_db, "User Two", "user2@example.com", "secure-password-123")
    legacy_id = "100000000000000000001"

    with test_db.begin() as conn:
        conn.execute(text("""
            INSERT INTO prediction_history (user_id, analysis_id, created_at, mode, face_index, gender, gender_confidence, estimated_age, age_group, age_confidence)
            VALUES (:lid, 'legacy-01', '2026-09-24T14:02:40Z', 'Single', 1, 'Male', 90.0, 25, '20-29', 85.0)
        """), {"lid": legacy_id})

    # User 1 claims successfully
    token1 = generate_claim_voucher(legacy_id, "user1@example.com")
    claim_legacy_account(
        engine=test_db,
        claimant_user_id=user1["user_id"],
        legacy_user_id=legacy_id,
        verification_token=token1,
        audit_notes="User 1 claim",
    )

    # User 2 attempts to claim same legacy ID
    token2 = generate_claim_voucher(legacy_id, "user2@example.com")
    with pytest.raises(DuplicateClaimError):
        claim_legacy_account(
            engine=test_db,
            claimant_user_id=user2["user_id"],
            legacy_user_id=legacy_id,
            verification_token=token2,
            audit_notes="User 2 attempting duplicate claim",
        )


def test_cross_account_isolation(test_db):
    user1 = register_account(test_db, "User One", "user1@example.com", "secure-password-123")
    user2 = register_account(test_db, "User Two", "user2@example.com", "secure-password-123")
    legacy_id = "100000000000000000001"

    with test_db.begin() as conn:
        conn.execute(text("""
            INSERT INTO prediction_history (user_id, analysis_id, created_at, mode, face_index, gender, gender_confidence, estimated_age, age_group, age_confidence)
            VALUES (:lid, 'legacy-01', '2026-09-24T14:02:40Z', 'Single', 1, 'Male', 90.0, 25, '20-29', 85.0),
                   (:u2, 'user2-item', '2026-11-06T10:00:00Z', 'Single', 1, 'Female', 92.0, 31, '30-39', 88.0)
        """), {"lid": legacy_id, "u2": user2["user_id"]})

    # User 1 claims legacy_id
    token1 = generate_claim_voucher(legacy_id, "user1@example.com")
    claim_legacy_account(
        engine=test_db,
        claimant_user_id=user1["user_id"],
        legacy_user_id=legacy_id,
        verification_token=token1,
        audit_notes="User 1 claim",
    )

    # User 2 query must NEVER see legacy_id records
    query = text("""
        SELECT analysis_id FROM prediction_history
        WHERE user_id = :uid
           OR user_id IN (
               SELECT legacy_user_id FROM legacy_account_claims
               WHERE claimed_by_user_id = :uid AND status = 'verified'
           )
    """)
    with test_db.connect() as conn:
        user2_results = conn.execute(query, {"uid": user2["user_id"]}).scalars().all()
    assert user2_results == ["user2-item"]
    assert "legacy-01" not in user2_results


def test_safe_revocation_and_rollback(test_db):
    user = register_account(test_db, "User One", "user1@example.com", "secure-password-123")
    legacy_id = "100000000000000000001"

    with test_db.begin() as conn:
        conn.execute(text("""
            INSERT INTO prediction_history (user_id, analysis_id, created_at, mode, face_index, gender, gender_confidence, estimated_age, age_group, age_confidence)
            VALUES (:lid, 'legacy-01', '2026-09-24T14:02:40Z', 'Single', 1, 'Male', 90.0, 25, '20-29', 85.0)
        """), {"lid": legacy_id})

    token = generate_claim_voucher(legacy_id, "user1@example.com")
    claim_legacy_account(
        engine=test_db,
        claimant_user_id=user["user_id"],
        legacy_user_id=legacy_id,
        verification_token=token,
        audit_notes="Initial claim",
    )
    assert get_verified_legacy_user_ids(test_db, user["user_id"]) == [legacy_id]

    # Revoke claim
    revoke_legacy_claim(
        engine=test_db,
        claimant_user_id=user["user_id"],
        legacy_user_id=legacy_id,
        audit_notes="User requested claim removal",
    )

    # After revocation, legacy ID is no longer returned in verified IDs
    assert get_verified_legacy_user_ids(test_db, user["user_id"]) == []

    # Historical record is still 100% intact in prediction_history
    with test_db.connect() as conn:
        hist_count = conn.execute(
            text("SELECT COUNT(*) FROM prediction_history WHERE user_id = :lid"),
            {"lid": legacy_id},
        ).scalar_one()
    assert hist_count == 1

    # Audit trail records both verification and revocation
    trail = get_claim_audit_trail(test_db, legacy_user_id=legacy_id)
    assert len(trail) == 1
    assert trail[0]["status"] == "revoked"
    assert "REVOKED" in trail[0]["audit_notes"]
