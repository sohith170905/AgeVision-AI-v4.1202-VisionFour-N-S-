"""Comprehensive test suite for Phase 1: API Security & Status Endpoints."""

import os
import pytest
from fastapi.testclient import TestClient

# Set test API key before importing app
TEST_API_KEY = "test_phase1_api_key_secure_32_chars"
os.environ["AGE_GENDER_API_KEY"] = TEST_API_KEY

from api.main import app

client = TestClient(app)
VALID_AUTH = {"Authorization": f"Bearer {TEST_API_KEY}"}
INVALID_AUTH = {"Authorization": "Bearer wrong_secret_key_value"}


def test_health_endpoint():
    """Verify unauthenticated health endpoint works as expected."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "service" in data
    assert "version" in data


def test_models_endpoint_auth():
    """Verify authentication for /api/v1/models."""
    # No auth
    res_no_auth = client.get("/api/v1/models")
    assert res_no_auth.status_code == 401

    # Invalid auth
    res_bad_auth = client.get("/api/v1/models", headers=INVALID_AUTH)
    assert res_bad_auth.status_code == 401

    # Valid auth
    res_valid = client.get("/api/v1/models", headers=VALID_AUTH)
    assert res_valid.status_code == 200
    assert "models" in res_valid.json()
    assert len(res_valid.json()["models"]) > 0


@pytest.mark.parametrize("path", ["/api/v1/analysis/status", "/api/analysis/status"])
def test_analysis_status_get_authentication(path):
    """Verify GET /api/analysis/status and /api/v1/analysis/status reject unauthorized calls."""
    # No auth
    res = client.get(path)
    assert res.status_code == 401
    assert "error" in res.json()
    assert res.json()["error"]["code"] == "unauthorized"

    # Invalid token
    res = client.get(path, headers=INVALID_AUTH)
    assert res.status_code == 401
    assert res.json()["error"]["code"] == "unauthorized"


@pytest.mark.parametrize("path", ["/api/v1/analysis/status", "/api/analysis/status"])
def test_analysis_status_get_success(path):
    """Verify GET status returns approved contract structure with 200 OK."""
    res = client.get(path, headers=VALID_AUTH)
    assert res.status_code == 200
    data = res.json()

    # Required contract fields
    assert data["status"] == "operational"
    assert "service" in data
    assert "version" in data
    assert data["engine"] == "synchronous_direct_inference"
    assert data["queue_depth"] == 0
    assert "timestamp" in data

    # Active model verification
    assert "active_model" in data
    assert data["active_model"]["id"] == "agevision_onnx"
    assert data["active_model"]["ready"] is True

    # Capabilities verification
    caps = data["capabilities"]
    assert caps["face_detection"] is True
    assert caps["age_estimation"] is True
    assert caps["gender_classification"] is True
    assert caps["emotion_detection"] is True


@pytest.mark.parametrize("path", ["/api/v1/analysis/status", "/api/analysis/status"])
def test_analysis_status_post_authentication(path):
    """Verify POST status endpoint requires authentication."""
    res = client.post(path, json={"job_id": "test-123"})
    assert res.status_code == 401

    res = client.post(path, json={"job_id": "test-123"}, headers=INVALID_AUTH)
    assert res.status_code == 401


@pytest.mark.parametrize("path", ["/api/v1/analysis/status", "/api/analysis/status"])
def test_analysis_status_post_success(path):
    """Verify POST status endpoint handles job_id payload and empty payload."""
    # With explicit job_id
    res = client.post(path, json={"job_id": "job-abc-456"}, headers=VALID_AUTH)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert data["job_id"] == "job-abc-456"
    assert data["engine"] == "synchronous_direct_inference"
    assert "timestamp" in data

    # With empty payload
    res_empty = client.post(path, json={}, headers=VALID_AUTH)
    assert res_empty.status_code == 200
    data_empty = res_empty.json()
    assert data_empty["status"] == "completed"
    assert data_empty["job_id"] == "synchronous-inline"


def test_analyze_endpoint_validation():
    """Verify /api/v1/analyze rejects missing payload with 422."""
    res = client.post("/api/v1/analyze", headers=VALID_AUTH)
    assert res.status_code == 415 or res.status_code == 422
