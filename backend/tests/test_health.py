"""Automated tests for GET /health."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_health_returns_expected_status_and_version() -> None:
    """Verify GET /health returns the documented service metadata."""
    client = TestClient(create_app())
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "VisionAssist Backend",
        "version": "0.1.0",
    }
    assert "X-Request-ID" in response.headers
