"""Automated tests for POST /analyze authentication and Docker binding defaults."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.api.routes import _constant_time_equals
from app.core.config import Settings
from app.main import create_app
from app.modules.depth_estimation import DepthEstimator
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.modules.vlm import BaseVLMProvider
from app.schemas.response import AnalyzeResponse, ErrorResponse
from app.services.vlm_service import VLMService

_TEST_API_KEY = "test-visionassist-secret-key"


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 90, 180)).save(buf, format="PNG")
    return buf.getvalue()


class _EmptyYoloBoxes:
    def __init__(self) -> None:
        self.xyxy = np.empty((0, 4))
        self.conf = np.empty((0,))
        self.cls = np.empty((0,))

    def __len__(self) -> int:
        return 0


class _EmptyYoloResult:
    def __init__(self) -> None:
        self.boxes = _EmptyYoloBoxes()
        self.names: dict[int, str] = {}


class _StubYOLO:
    def predict(self, **kwargs: Any) -> list[_EmptyYoloResult]:
        return [_EmptyYoloResult()]


class _StubOCR:
    def predict(self, image: np.ndarray) -> list[dict[str, Any]]:
        return [{"rec_texts": [], "rec_scores": [], "rec_boxes": np.array([])}]


class _StubDepthOutput:
    def __init__(self) -> None:
        self.predicted_depth = torch.linspace(8.0, 1.0, steps=64).repeat(64, 1).unsqueeze(0)


class _StubDepthProcessor:
    def __call__(self, images: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"pixel_values": torch.zeros((1, 3, 64, 64), dtype=torch.float32)}


class _StubDepthModel:
    def to(self, device: str) -> _StubDepthModel:
        return self

    def eval(self) -> _StubDepthModel:
        return self

    def __call__(self, **kwargs: Any) -> _StubDepthOutput:
        return _StubDepthOutput()


class _StubVLMProvider(BaseVLMProvider):
    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return "moondream:latest"

    def generate_description(
        self, *, image_bytes: bytes, system_prompt: str, user_prompt: str
    ) -> str:
        return "Stub scene."


def _build_client(settings: Settings) -> TestClient:
    vlm_service = (
        VLMService(settings=settings, provider=_StubVLMProvider())
        if settings.vlm_enabled
        else None
    )
    app = create_app(
        settings=settings,
        object_detector=ObjectDetector(settings=settings, model_factory=lambda _: _StubYOLO()),
        text_recognizer=TextRecognizer(settings=settings, engine_factory=lambda **_: _StubOCR()),
        depth_estimator=DepthEstimator(
            settings=settings,
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel()),
        ),
        vlm_service=vlm_service,
    )
    return TestClient(app)


def _assert_unauthorized_response(response: httpx.Response | Any) -> None:
    assert response.status_code == 401
    assert response.headers.get("WWW-Authenticate") == "Bearer"
    assert "Retry-After" not in response.headers
    body = ErrorResponse.model_validate(response.json())
    assert body.status == "error"
    assert body.error_code == "unauthorized"
    assert body.message
    assert body.request_id
    assert response.headers["X-Request-ID"] == body.request_id
    assert _TEST_API_KEY not in response.text


def test_default_dev_settings_leave_auth_disabled() -> None:
    """Default local development config preserves unauthenticated /analyze workflow."""
    settings = Settings()
    assert not settings.is_api_auth_enabled

    client = _build_client(settings)
    response = client.post(
        "/analyze",
        files={"file": ("sample.png", _make_png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    AnalyzeResponse.model_validate(response.json())


def test_health_remains_unauthenticated_when_api_key_configured() -> None:
    """GET /health stays accessible for container probes even when auth is enabled."""
    client = _build_client(Settings(api_key=_TEST_API_KEY))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_analyze_rejects_missing_credentials_with_401_error_response() -> None:
    """Missing credentials return 401 ErrorResponse before upload/file validation."""
    client = _build_client(Settings(api_key=_TEST_API_KEY))

    # Even with a valid file upload
    with_file = client.post(
        "/analyze",
        files={"file": ("sample.png", _make_png_bytes(), "image/png")},
    )
    _assert_unauthorized_response(with_file)

    # Even when the multipart file field is omitted (runs before 422 validation)
    without_file = client.post("/analyze")
    _assert_unauthorized_response(without_file)


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": "wrong-key"},
        {"X-API-Key": ""},
        {"X-API-Key": "   "},
        {"X-API-Key": b"caf\xe9-invalid-key"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer   "},
        {"Authorization": "Bearer wrong-key"},
        {"Authorization": b"Bearer caf\xe9-invalid-key"},
        {"Authorization": f"Bearer {_TEST_API_KEY}", "X-API-Key": "wrong-key"},
        {"Authorization": "Bearer wrong-key", "X-API-Key": _TEST_API_KEY},
    ],
)
def test_analyze_rejects_invalid_or_malformed_credentials(
    headers: dict[str, str | bytes],
) -> None:
    """Invalid, malformed, non-ASCII, or mismatched credentials return 401 ErrorResponse."""
    client = _build_client(Settings(api_key=_TEST_API_KEY))
    response = client.post(
        "/analyze",
        headers=headers,
        files={"file": ("sample.png", _make_png_bytes(), "image/png")},
    )
    _assert_unauthorized_response(response)


def test_constant_time_equals_handles_non_ascii_safely() -> None:
    """Non-ASCII credential strings do not raise TypeError in compare_digest."""
    assert _constant_time_equals("café-invalid-key", _TEST_API_KEY) is False
    assert _constant_time_equals(_TEST_API_KEY, _TEST_API_KEY) is True


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": _TEST_API_KEY},
        {"X-API-Key": f"  {_TEST_API_KEY}  "},
        {"Authorization": f"Bearer {_TEST_API_KEY}"},
        {"Authorization": f"bearer {_TEST_API_KEY}"},
        {"Authorization": f"Bearer {_TEST_API_KEY}", "X-API-Key": _TEST_API_KEY},
    ],
)
def test_analyze_allows_valid_api_key_or_bearer_token(headers: dict[str, str]) -> None:
    """Valid X-API-Key or Bearer token passes through to POST /analyze."""
    client = _build_client(Settings(api_key=_TEST_API_KEY))
    response = client.post(
        "/analyze",
        headers=headers,
        files={"file": ("sample.png", _make_png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)
    assert data["status"] == "success"


def test_unauthenticated_request_rejected_while_limiter_occupied() -> None:
    """Auth check runs before semaphore acquisition so unauthenticated callers get 401, not 503."""
    settings = Settings(
        api_key=_TEST_API_KEY,
        max_concurrent_analyses=1,
        analysis_queue_timeout_seconds=0.0,
    )
    app = _build_client(settings).app
    payload = _make_png_bytes()

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            async with app.state.analysis_limiter.acquire_slot():
                unauth = await client.post(
                    "/analyze",
                    files={"file": ("sample.png", payload, "image/png")},
                )
                _assert_unauthorized_response(unauth)

                authed = await client.post(
                    "/analyze",
                    headers={"Authorization": f"Bearer {_TEST_API_KEY}"},
                    files={"file": ("sample.png", payload, "image/png")},
                )
                assert authed.status_code == 503
                assert authed.json()["error_code"] == "service_busy"

    asyncio.run(_scenario())


def test_settings_fail_closed_for_auth_enabled_or_non_dev_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings refuse startup when auth is enabled or ENVIRONMENT is non-local without API_KEY."""
    with pytest.raises(ValueError, match="API_KEY"):
        Settings(api_auth_enabled=True)

    with pytest.raises(ValueError, match="API_KEY"):
        Settings(api_auth_enabled=True, api_key="   ")

    with pytest.raises(ValueError, match="API_KEY"):
        Settings(environment="production")

    prod_settings = Settings(environment="production", api_key=_TEST_API_KEY)
    assert prod_settings.is_api_auth_enabled
    assert _TEST_API_KEY not in repr(prod_settings)

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("API_AUTH_ENABLED", "false")
    monkeypatch.setenv("API_KEY", "   ")
    blank_env = Settings.from_env()
    assert blank_env.api_key is None
    assert not blank_env.is_api_auth_enabled

    monkeypatch.setenv("API_KEY", f"  {_TEST_API_KEY}  ")
    keyed_env = Settings.from_env()
    assert keyed_env.api_key == _TEST_API_KEY
    assert keyed_env.is_api_auth_enabled


def test_cors_preflight_allows_auth_headers() -> None:
    """CORS preflight allows Authorization and X-API-Key headers."""
    client = _build_client(Settings(api_key=_TEST_API_KEY))
    response = client.options(
        "/analyze",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, X-API-Key",
        },
    )
    assert response.status_code == 200
    allow_headers = response.headers.get("access-control-allow-headers", "").lower()
    assert "authorization" in allow_headers
    assert "x-api-key" in allow_headers


def test_docker_compose_defaults_to_localhost_binding() -> None:
    """Verify docker-compose.yml binds 127.0.0.1:8000:8000 by default."""
    compose_path = Path(__file__).resolve().parents[2] / "docker-compose.yml"
    if not compose_path.is_file():
        pytest.skip("docker-compose.yml is outside the backend container build context")
    compose_text = compose_path.read_text(encoding="utf-8")
    assert '"${BIND_HOST:-127.0.0.1}:8000:8000"' in compose_text
    assert '"8000:8000"' not in compose_text
