"""Automated tests for POST /analyze."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings, get_settings
from app.main import create_app


def _make_image_bytes(fmt: str, width: int, height: int) -> bytes:
    """Create an in-memory image of the specified format and dimensions."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(42, 120, 200))
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_analyze_valid_jpeg_returns_actual_metadata_and_schema() -> None:
    """Verify valid JPEG upload returns actual dimensions, format, and Phase 1 schema."""
    client = TestClient(create_app())
    payload = _make_image_bytes("JPEG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("untrusted_name.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()

    assert isinstance(data["request_id"], str) and len(data["request_id"]) > 0
    assert data["status"] == "success"
    assert (
        data["message"]
        == "Image received successfully. AI processing will be added in subsequent phases."
    )
    assert data["image"] == {
        "format": "JPEG",
        "width": 320,
        "height": 240,
    }
    assert data["analysis"] == {
        "objects": [],
        "recognized_text": [],
        "depth": None,
        "scene_description": None,
    }


def test_analyze_valid_png_and_webp() -> None:
    """Verify valid PNG and WebP uploads return their actual formats and dimensions."""
    client = TestClient(create_app())

    for fmt, mime, dims in [
        ("PNG", "image/png", (640, 360)),
        ("WEBP", "image/webp", (150, 90)),
    ]:
        payload = _make_image_bytes(fmt, *dims)
        response = client.post(
            "/analyze",
            files={"file": (f"sample.{fmt.lower()}", payload, mime)},
        )
        assert response.status_code == 200
        assert response.json()["image"] == {
            "format": fmt,
            "width": dims[0],
            "height": dims[1],
        }


def test_analyze_empty_file_rejected() -> None:
    """Verify an empty file upload is rejected with HTTP 400."""
    client = TestClient(create_app())
    response = client.post(
        "/analyze",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )

    assert response.status_code == 400
    data = response.json()
    assert data["status"] == "error"
    assert data["error_code"] == "empty_file"


def test_analyze_unsupported_content_type_rejected() -> None:
    """Verify non-image content types are rejected with HTTP 415."""
    client = TestClient(create_app())
    response = client.post(
        "/analyze",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )

    assert response.status_code == 415
    data = response.json()
    assert data["status"] == "error"
    assert data["error_code"] == "unsupported_media_type"


def test_analyze_spoofed_gif_content_type_rejected() -> None:
    """Verify a GIF payload claiming image/jpeg is rejected by decoded format check."""
    client = TestClient(create_app())
    gif_bytes = _make_image_bytes("GIF", 64, 64)

    response = client.post(
        "/analyze",
        files={"file": ("fake.jpg", gif_bytes, "image/jpeg")},
    )

    assert response.status_code == 415
    assert response.json()["error_code"] == "unsupported_media_type"


def test_analyze_corrupted_image_rejected() -> None:
    """Verify corrupted bytes with an image content type are rejected with HTTP 400."""
    client = TestClient(create_app())
    response = client.post(
        "/analyze",
        files={"file": ("broken.png", b"\x89PNG\r\n\x1a\nnot-valid-png", "image/png")},
    )

    assert response.status_code == 400
    data = response.json()
    assert data["status"] == "error"
    assert data["error_code"] == "invalid_image"


def test_analyze_oversized_file_rejected() -> None:
    """Verify uploads exceeding the configured size limit are rejected with HTTP 413."""
    test_app = create_app()
    test_app.dependency_overrides[get_settings] = lambda: Settings(max_upload_size_mb=1)
    client = TestClient(test_app)

    oversized_payload = b"\xff\xd8\xff" + b"0" * (1024 * 1024 + 128)
    response = client.post(
        "/analyze",
        files={"file": ("large.jpg", oversized_payload, "image/jpeg")},
    )

    assert response.status_code == 413
    data = response.json()
    assert data["status"] == "error"
    assert data["error_code"] == "payload_too_large"


def test_failed_request_does_not_affect_subsequent_requests() -> None:
    """Verify request isolation after a failed upload."""
    client = TestClient(create_app())

    bad = client.post(
        "/analyze",
        files={"file": ("bad.jpg", b"corrupted", "image/jpeg")},
    )
    assert bad.status_code == 400

    good_payload = _make_image_bytes("PNG", 100, 80)
    good = client.post(
        "/analyze",
        files={"file": ("ok.png", good_payload, "image/png")},
    )
    assert good.status_code == 200
    assert good.json()["image"] == {"format": "PNG", "width": 100, "height": 80}
