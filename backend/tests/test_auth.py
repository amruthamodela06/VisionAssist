"""Security, authentication, session, rate-limit, and Docker exposure tests (issue #66)."""

from __future__ import annotations

import base64
import hmac
import hashlib
import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr, ValidationError

from app.core.auth import (
    AuthRateLimiter,
    issue_session_token,
    verify_session_token,
)
from app.core.config import Settings
from app.core.exceptions import UnauthorizedError
from app.main import create_app
from app.modules.depth_estimation import DepthEstimator
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.services.vlm_service import VLMService
from tests.test_analyze import (
    _StubDepthModel,
    _StubDepthProcessor,
    _StubPaddleOCR,
    _StubVLMProvider,
    _StubYOLO,
)

_TEST_SIGNING_SECRET = "signing-secret-material-at-least-32-chars-001"
_TEST_PAIRING_SECRET = "pairing-secret-material-at-least-32-chars-002"


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 90, 180)).save(buf, format="PNG")
    return buf.getvalue()


def _auth_settings(**overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "environment": "production",
        "api_token_signing_secret": SecretStr(_TEST_SIGNING_SECRET),
        "api_pairing_secret": SecretStr(_TEST_PAIRING_SECRET),
        "api_token_ttl_seconds": 900,
    }
    params.update(overrides)
    return Settings(**params)


def _build_secured_client(
    settings: Settings | None = None,
    *,
    yolo_spy: _StubYOLO | None = None,
    ocr_spy: _StubPaddleOCR | None = None,
) -> tuple[TestClient, _StubYOLO, _StubPaddleOCR]:
    active_settings = settings or _auth_settings()
    yolo = yolo_spy or _StubYOLO()
    ocr = ocr_spy or _StubPaddleOCR()
    app = create_app(
        settings=active_settings,
        object_detector=ObjectDetector(settings=active_settings, model_factory=lambda _: yolo),
        text_recognizer=TextRecognizer(settings=active_settings, engine_factory=lambda **_: ocr),
        depth_estimator=DepthEstimator(
            settings=active_settings,
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel()),
        ),
        vlm_service=VLMService(settings=active_settings, provider=_StubVLMProvider()),
    )
    return TestClient(app), yolo, ocr


def _forge_token(
    *,
    header: dict[str, Any],
    payload: dict[str, Any],
    signing_secret: str = _TEST_SIGNING_SECRET,
) -> str:
    def _b64(obj: dict[str, Any]) -> str:
        raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    h_b64 = _b64(header)
    p_b64 = _b64(payload)
    sig = hmac.new(
        signing_secret.encode("utf-8"),
        f"{h_b64}.{p_b64}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    s_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")
    return f"{h_b64}.{p_b64}.{s_b64}"


def test_post_auth_session_issues_15min_bearer_token_and_authorizes_analyze() -> None:
    """Valid pairing credential mints a 15m HMAC token that authorizes POST /analyze."""
    client, yolo, ocr = _build_secured_client()
    with client:
        session_resp = client.post(
            "/auth/session",
            json={
                "pairing_credential": _TEST_PAIRING_SECRET,
                "device_id": "pixel-8-test",
            },
        )
        assert session_resp.status_code == 200
        assert session_resp.headers.get("Cache-Control") == "no-store"
        body = session_resp.json()
        assert body["token_type"] == "bearer"
        assert body["expires_in"] == 900
        token = body["access_token"]
        assert isinstance(token, str) and token.count(".") == 2

        claims = verify_session_token(token, _auth_settings())
        assert claims.sub == "pixel-8-test"
        assert claims.iss == "visionassist-backend"
        assert claims.aud == "visionassist-mobile"
        assert claims.exp - claims.iat == 900
        assert len(claims.jti) >= 16

        analyze_resp = client.post(
            "/analyze",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("scene.png", _make_png_bytes(), "image/png")},
        )
        assert analyze_resp.status_code == 200
        payload = analyze_resp.json()
        assert payload["status"] == "success"
        assert yolo.predict_calls == 1
        assert ocr.predict_calls == 1


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Basic abcdef"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer not-a-jwt"},
        {"Authorization": "Bearer a.b"},
        {"Authorization": "Bearer extra token parts"},
    ],
)
def test_missing_or_malformed_credentials_rejected_before_upload_or_inference(
    headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing or malformed credentials return 401 before buffering uploads or running AI."""
    from app.api import routes

    async def _fail_if_buffered(**_: Any) -> bytes:
        raise AssertionError("Upload buffering must not run for unauthorized requests")

    monkeypatch.setattr(routes, "_read_upload_bounded", _fail_if_buffered)
    client, yolo, ocr = _build_secured_client()

    with client:
        resp = client.post(
            "/analyze",
            headers=headers,
            files={"file": ("scene.png", _make_png_bytes(), "image/png")},
        )

    assert resp.status_code == 401
    assert resp.headers.get("WWW-Authenticate") == "Bearer"
    assert "X-Request-ID" in resp.headers
    data = resp.json()
    assert data["status"] == "error"
    assert data["error_code"] == "unauthorized"
    assert _TEST_SIGNING_SECRET not in resp.text
    assert _TEST_PAIRING_SECRET not in resp.text
    assert yolo.predict_calls == 0
    assert ocr.predict_calls == 0


def test_expired_wrong_signature_issuer_and_audience_tokens_rejected() -> None:
    """Expired tokens and mismatched signature, issuer, audience, or alg are rejected."""
    settings = _auth_settings()
    client, yolo, ocr = _build_secured_client(settings)
    now = int(time.time())

    # Expired 1 second ago
    expired_token, _ = issue_session_token(settings, now=now - 901)
    # Wrong signing secret
    bad_sig_token, _ = issue_session_token(
        _auth_settings(api_token_signing_secret=SecretStr("different-signing-secret-material-32-chars")),
        now=now,
    )
    # Wrong issuer
    bad_iss_token = _forge_token(
        header={"alg": "HS256", "typ": "JWT"},
        payload={
            "sub": "mobile",
            "jti": "abcdefghijklmnopqrstuvwx",
            "iss": "other-issuer",
            "aud": "visionassist-mobile",
            "iat": now,
            "exp": now + 900,
        },
    )
    # Wrong audience
    bad_aud_token = _forge_token(
        header={"alg": "HS256", "typ": "JWT"},
        payload={
            "sub": "mobile",
            "jti": "abcdefghijklmnopqrstuvwx",
            "iss": "visionassist-backend",
            "aud": "other-audience",
            "iat": now,
            "exp": now + 900,
        },
    )
    # Alg=none tamper attempt
    alg_none_token = _forge_token(
        header={"alg": "none", "typ": "JWT"},
        payload={
            "sub": "mobile",
            "jti": "abcdefghijklmnopqrstuvwx",
            "iss": "visionassist-backend",
            "aud": "visionassist-mobile",
            "iat": now,
            "exp": now + 900,
        },
    )

    with client:
        for bad_token in (
            expired_token,
            bad_sig_token,
            bad_iss_token,
            bad_aud_token,
            alg_none_token,
        ):
            with pytest.raises(UnauthorizedError):
                verify_session_token(bad_token, settings, now=now)
            resp = client.post(
                "/analyze",
                headers={"Authorization": f"Bearer {bad_token}"},
                files={"file": ("scene.png", _make_png_bytes(), "image/png")},
            )
            assert resp.status_code == 401
            assert resp.json()["error_code"] == "unauthorized"

    assert yolo.predict_calls == 0
    assert ocr.predict_calls == 0


def test_jti_tokens_are_unique_and_pairing_credential_errors_are_uniform() -> None:
    """Tokens get unique secure JTIs; invalid pairing credentials return uniform 401."""
    settings = _auth_settings()
    t1, _ = issue_session_token(settings)
    t2, _ = issue_session_token(settings)
    c1 = verify_session_token(t1, settings)
    c2 = verify_session_token(t2, settings)
    assert c1.jti != c2.jti
    assert len(c1.jti) >= 24

    client, _, _ = _build_secured_client(settings)
    with client:
        bad1 = client.post(
            "/auth/session",
            json={"pairing_credential": "completely-wrong"},
        )
        bad2 = client.post(
            "/auth/session",
            json={"pairing_credential": _TEST_PAIRING_SECRET[:-1] + "X"},
        )
        assert bad1.status_code == 401
        assert bad2.status_code == 401
        assert bad1.json()["message"] == bad2.json()["message"]
        assert bad1.json()["error_code"] == "unauthorized"


def test_auth_session_rate_limiting_blocks_bruteforce() -> None:
    """Repeated /auth/session attempts trigger 429 rate_limit_exceeded with Retry-After."""
    settings = _auth_settings(
        auth_session_rate_limit_max_attempts=3,
        auth_session_rate_limit_window_seconds=60,
    )
    client, _, _ = _build_secured_client(settings)
    with client:
        for _ in range(3):
            resp = client.post("/auth/session", json={"pairing_credential": "wrong"})
            assert resp.status_code == 401

        limited = client.post("/auth/session", json={"pairing_credential": _TEST_PAIRING_SECRET})
        assert limited.status_code == 429
        assert limited.json()["error_code"] == "rate_limit_exceeded"
        assert int(limited.headers["Retry-After"]) >= 1

    # Sliding window resets after expiry
    limiter = AuthRateLimiter(max_attempts=2, window_seconds=10)
    assert limiter.check_and_record("1.2.3.4", now=100.0) == (True, 0)
    assert limiter.check_and_record("1.2.3.4", now=101.0) == (True, 0)
    allowed, retry_after = limiter.check_and_record("1.2.3.4", now=102.0)
    assert not allowed and retry_after >= 8
    assert limiter.check_and_record("1.2.3.4", now=111.0) == (True, 0)


def test_health_endpoint_stays_unauthenticated_and_non_sensitive() -> None:
    """GET /health remains reachable for probes and leaks no secret fields."""
    client, _, _ = _build_secured_client(_auth_settings())
    with client:
        resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "healthy",
        "service": "VisionAssist Backend",
        "version": "0.1.0",
    }
    assert _TEST_SIGNING_SECRET not in resp.text
    assert _TEST_PAIRING_SECRET not in resp.text


def test_fail_closed_configuration_for_production_staging_and_unconfigured_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production/staging fail closed without strong distinct secrets; dev bypass forbidden in non-local."""
    for env in ("production", "staging"):
        with pytest.raises(ValidationError):
            Settings(environment=env)
        with pytest.raises(ValidationError):
            Settings(
                environment=env,
                api_dev_bypass_auth=True,
                api_token_signing_secret=SecretStr(_TEST_SIGNING_SECRET),
                api_pairing_secret=SecretStr(_TEST_PAIRING_SECRET),
            )
        with pytest.raises(ValidationError):
            Settings(
                environment=env,
                api_auth_enabled=False,
                api_token_signing_secret=SecretStr(_TEST_SIGNING_SECRET),
                api_pairing_secret=SecretStr(_TEST_PAIRING_SECRET),
            )
        with pytest.raises(ValidationError):
            Settings(
                environment=env,
                api_token_signing_secret=SecretStr("short"),
                api_pairing_secret=SecretStr(_TEST_PAIRING_SECRET),
            )
        with pytest.raises(ValidationError):
            Settings(
                environment=env,
                api_token_signing_secret=SecretStr(_TEST_SIGNING_SECRET),
                api_pairing_secret=SecretStr(_TEST_SIGNING_SECRET),
            )

    # Development without secrets & without explicit bypass fails closed at lifespan startup and /analyze
    unconfigured_app = create_app(settings=Settings(environment="development"))
    with pytest.raises(ValueError, match="API_TOKEN_SIGNING_SECRET"):
        with TestClient(unconfigured_app):
            pass

    no_lifespan_client = TestClient(unconfigured_app)
    unauthorized_resp = no_lifespan_client.post(
        "/analyze",
        files={"file": ("scene.png", _make_png_bytes(), "image/png")},
    )
    assert unauthorized_resp.status_code == 401

    # Settings.from_env() honors non-local fail-closed enforcement
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("API_TOKEN_SIGNING_SECRET", raising=False)
    monkeypatch.delenv("API_PAIRING_SECRET", raising=False)
    with pytest.raises(ValidationError):
        Settings.from_env()


def test_secrets_never_appear_in_repr_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    """Secrets and access tokens must not leak into Settings repr or structured logs."""
    settings = _auth_settings()
    settings_repr = repr(settings)
    assert _TEST_SIGNING_SECRET not in settings_repr
    assert _TEST_PAIRING_SECRET not in settings_repr

    client, _, _ = _build_secured_client(settings)
    with caplog.at_level(logging.INFO), client:
        s_resp = client.post(
            "/auth/session",
            json={"pairing_credential": _TEST_PAIRING_SECRET},
        )
        token = s_resp.json()["access_token"]
        client.post(
            "/analyze",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("scene.png", _make_png_bytes(), "image/png")},
        )
        client.post(
            "/analyze",
            headers={"Authorization": "Bearer tampered.token.value"},
            files={"file": ("scene.png", _make_png_bytes(), "image/png")},
        )

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert _TEST_SIGNING_SECRET not in combined_logs
    assert _TEST_PAIRING_SECRET not in combined_logs
    assert token not in combined_logs
    assert "tampered.token.value" not in combined_logs


def test_cors_preflight_allows_authorization_header() -> None:
    """CORS preflight allows Authorization header alongside Content-Type and X-Request-ID."""
    client, _, _ = _build_secured_client()
    with client:
        resp = client.options(
            "/analyze",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
    assert resp.status_code == 200
    allowed = resp.headers.get("access-control-allow-headers", "").lower()
    assert "authorization" in allowed


def test_docker_compose_defaults_to_localhost_binding_and_auth_enabled() -> None:
    """Verify docker-compose.yml binds 127.0.0.1:8000:8000 by default and enables auth."""
    compose_path = Path(__file__).resolve().parents[2] / "docker-compose.yml"
    if not compose_path.is_file():
        pytest.skip("docker-compose.yml is outside backend container build context")
    compose_text = compose_path.read_text(encoding="utf-8")
    assert '"${BIND_HOST:-127.0.0.1}:8000:8000"' in compose_text
    assert '"8000:8000"' not in compose_text
    assert "API_AUTH_ENABLED: ${API_AUTH_ENABLED:-true}" in compose_text
    assert "API_DEV_BYPASS_AUTH: ${API_DEV_BYPASS_AUTH:-false}" in compose_text
