"""Automated API tests for POST /analyze (Phase 1 validation + Phase 2 integration)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings, get_settings
from app.main import create_app
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.schemas.response import AnalyzeResponse


def _make_image_bytes(fmt: str, width: int, height: int) -> bytes:
    """Create an in-memory image of the specified format and dimensions."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(42, 120, 200))
    img.save(buf, format=fmt)
    return buf.getvalue()


@dataclass
class _StubYoloBoxes:
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    def __len__(self) -> int:
        return len(self.xyxy)


@dataclass
class _StubYoloResult:
    boxes: _StubYoloBoxes
    names: dict[int, str]


class _StubYOLO:
    def __init__(
        self,
        detections: list[tuple[list[float], float, int, str]] | None = None,
        raise_on_predict: Exception | None = None,
    ) -> None:
        self._detections = detections or []
        self._raise_on_predict = raise_on_predict
        self.predict_calls = 0

    def predict(self, **kwargs: Any) -> list[_StubYoloResult]:
        self.predict_calls += 1
        if self._raise_on_predict is not None:
            raise self._raise_on_predict
        if not self._detections:
            return [
                _StubYoloResult(
                    boxes=_StubYoloBoxes(
                        xyxy=np.empty((0, 4)),
                        conf=np.empty((0,)),
                        cls=np.empty((0,)),
                    ),
                    names={},
                )
            ]
        xyxy = np.array([item[0] for item in self._detections], dtype=float)
        conf = np.array([item[1] for item in self._detections], dtype=float)
        cls_ids = np.array([item[2] for item in self._detections], dtype=float)
        names = {item[2]: item[3] for item in self._detections}
        return [
            _StubYoloResult(
                boxes=_StubYoloBoxes(xyxy=xyxy, conf=conf, cls=cls_ids),
                names=names,
            )
        ]


class _StubPaddleOCR:
    def __init__(
        self,
        texts: list[str] | None = None,
        scores: list[float] | None = None,
        boxes: list[list[int]] | None = None,
        raise_on_predict: Exception | None = None,
    ) -> None:
        self._texts = texts or []
        self._scores = scores or []
        self._boxes = boxes or []
        self._raise_on_predict = raise_on_predict
        self.predict_calls = 0

    def predict(self, image: np.ndarray) -> list[dict[str, Any]]:
        self.predict_calls += 1
        if self._raise_on_predict is not None:
            raise self._raise_on_predict
        return [
            {
                "rec_texts": self._texts,
                "rec_scores": self._scores,
                "rec_boxes": np.array(self._boxes) if self._boxes else np.array([]),
            }
        ]


def _build_test_client(
    *,
    yolo_model: Any | None = None,
    ocr_engine: Any | None = None,
    yolo_init_error: Exception | None = None,
    ocr_init_error: Exception | None = None,
) -> TestClient:
    """Create a TestClient with mocked CV/OCR dependencies (no network downloads)."""

    def _yolo_factory(_: str) -> Any:
        if yolo_init_error is not None:
            raise yolo_init_error
        return yolo_model if yolo_model is not None else _StubYOLO()

    def _ocr_factory(**_: Any) -> Any:
        if ocr_init_error is not None:
            raise ocr_init_error
        return ocr_engine if ocr_engine is not None else _StubPaddleOCR()

    app = create_app(
        object_detector=ObjectDetector(model_factory=_yolo_factory),
        text_recognizer=TextRecognizer(engine_factory=_ocr_factory),
    )
    return TestClient(app)


# ---------------------------------------------------------------------------
# Phase 1 baseline validation tests (preserved with mocked empty models)
# ---------------------------------------------------------------------------


def test_analyze_valid_jpeg_returns_actual_metadata_and_schema() -> None:
    """Verify valid JPEG upload returns actual dimensions, format, and Phase 2 schema."""
    client = _build_test_client()
    payload = _make_image_bytes("JPEG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("untrusted_name.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert isinstance(data["request_id"], str) and len(data["request_id"]) > 0
    assert data["status"] == "success"
    assert data["message"] == "Image analyzed successfully."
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
    assert data["module_status"] == {
        "object_detection": {"status": "success", "error": None},
        "ocr": {"status": "success", "error": None},
    }
    assert data["timings_ms"]["total_analysis_ms"] >= 0.0


def test_analyze_valid_png_and_webp() -> None:
    """Verify valid PNG and WebP uploads return their actual formats and dimensions."""
    client = _build_test_client()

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
    client = _build_test_client()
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
    client = _build_test_client()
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
    client = _build_test_client()
    gif_bytes = _make_image_bytes("GIF", 64, 64)

    response = client.post(
        "/analyze",
        files={"file": ("fake.jpg", gif_bytes, "image/jpeg")},
    )

    assert response.status_code == 415
    assert response.json()["error_code"] == "unsupported_media_type"


def test_analyze_corrupted_image_rejected() -> None:
    """Verify corrupted bytes with an image content type are rejected with HTTP 400."""
    client = _build_test_client()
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
    test_app = create_app(
        object_detector=ObjectDetector(model_factory=lambda _: _StubYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _StubPaddleOCR()),
    )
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
    client = _build_test_client()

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


# ---------------------------------------------------------------------------
# Phase 2 integration tests (YOLO11n + PaddleOCR)
# ---------------------------------------------------------------------------


def test_analyze_valid_image_with_both_modules_succeeding() -> None:
    """Verify /analyze returns real detection and OCR results when both succeed."""
    yolo_stub = _StubYOLO(
        detections=[
            ([10.0, 20.0, 150.0, 220.0], 0.94, 0, "person"),
            ([210.0, 40.0, 300.0, 190.0], 0.81, 56, "chair"),
        ]
    )
    ocr_stub = _StubPaddleOCR(
        texts=["EXIT"],
        scores=[0.97],
        boxes=[[100, 50, 200, 95]],
    )
    client = _build_test_client(yolo_model=yolo_stub, ocr_engine=ocr_stub)
    payload = _make_image_bytes("PNG", 409, 358)

    response = client.post(
        "/analyze",
        files={"file": ("scene.png", payload, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "success"
    assert data["message"] == "Image analyzed successfully."
    assert data["image"] == {"format": "PNG", "width": 409, "height": 358}
    assert data["analysis"]["objects"] == [
        {
            "label": "person",
            "confidence": 0.94,
            "bounding_box": {"x1": 10, "y1": 20, "x2": 150, "y2": 220},
        },
        {
            "label": "chair",
            "confidence": 0.81,
            "bounding_box": {"x1": 210, "y1": 40, "x2": 300, "y2": 190},
        },
    ]
    assert data["analysis"]["recognized_text"] == [
        {
            "text": "EXIT",
            "confidence": 0.97,
            "bounding_box": {"x1": 100, "y1": 50, "x2": 200, "y2": 95},
        }
    ]
    assert data["analysis"]["depth"] is None
    assert data["analysis"]["scene_description"] is None
    assert data["module_status"] == {
        "object_detection": {"status": "success", "error": None},
        "ocr": {"status": "success", "error": None},
    }
    assert data["timings_ms"]["object_detection_ms"] >= 0.0
    assert data["timings_ms"]["ocr_ms"] >= 0.0
    assert data["timings_ms"]["total_analysis_ms"] >= 0.0


def test_analyze_yolo_failure_while_ocr_succeeds() -> None:
    """Verify OCR results still return cleanly when YOLO fails."""
    yolo_stub = _StubYOLO(
        raise_on_predict=RuntimeError(r"C:\secret\internal\yolo11n.pt crashed")
    )
    ocr_stub = _StubPaddleOCR(
        texts=["OPEN"],
        scores=[0.95],
        boxes=[[20, 30, 120, 70]],
    )
    client = _build_test_client(yolo_model=yolo_stub, ocr_engine=ocr_stub)
    payload = _make_image_bytes("JPEG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("sign.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "partial_success"
    assert data["analysis"]["objects"] == []
    assert len(data["analysis"]["recognized_text"]) == 1
    assert data["analysis"]["recognized_text"][0]["text"] == "OPEN"
    assert data["module_status"]["object_detection"]["status"] == "error"
    det_err = data["module_status"]["object_detection"]["error"]
    assert det_err is not None and "C:\\secret" not in det_err
    assert data["module_status"]["ocr"] == {"status": "success", "error": None}


def test_analyze_ocr_failure_while_yolo_succeeds() -> None:
    """Verify YOLO results still return cleanly when OCR fails."""
    yolo_stub = _StubYOLO(
        detections=[([50.0, 60.0, 180.0, 220.0], 0.89, 56, "chair")]
    )
    ocr_stub = _StubPaddleOCR(
        raise_on_predict=RuntimeError(r"C:\internal\paddle_model failure")
    )
    client = _build_test_client(yolo_model=yolo_stub, ocr_engine=ocr_stub)
    payload = _make_image_bytes("PNG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("room.png", payload, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "partial_success"
    assert len(data["analysis"]["objects"]) == 1
    assert data["analysis"]["objects"][0]["label"] == "chair"
    assert data["analysis"]["recognized_text"] == []
    assert data["module_status"]["object_detection"] == {"status": "success", "error": None}
    assert data["module_status"]["ocr"]["status"] == "error"
    ocr_err = data["module_status"]["ocr"]["error"]
    assert ocr_err is not None and "C:\\internal" not in ocr_err


def test_analyze_both_modules_fail_does_not_report_success() -> None:
    """Verify both modules failing returns status='error' without crashing."""
    client = _build_test_client(
        yolo_init_error=OSError("Failed to load weights"),
        ocr_init_error=OSError("Failed to load OCR"),
    )
    payload = _make_image_bytes("JPEG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("test.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "error"
    assert data["analysis"]["objects"] == []
    assert data["analysis"]["recognized_text"] == []
    assert data["module_status"]["object_detection"]["status"] == "error"
    assert data["module_status"]["ocr"]["status"] == "error"


def test_models_are_initialized_once_and_reused_across_requests() -> None:
    """Verify YOLO and PaddleOCR models are instantiated once and reused across /analyze calls."""
    yolo_init_count = 0
    ocr_init_count = 0
    yolo_stub = _StubYOLO()
    ocr_stub = _StubPaddleOCR()

    def _yolo_factory(_: str) -> Any:
        nonlocal yolo_init_count
        yolo_init_count += 1
        return yolo_stub

    def _ocr_factory(**_: Any) -> Any:
        nonlocal ocr_init_count
        ocr_init_count += 1
        return ocr_stub

    app = create_app(
        object_detector=ObjectDetector(model_factory=_yolo_factory),
        text_recognizer=TextRecognizer(engine_factory=_ocr_factory),
    )
    client = TestClient(app)
    payload = _make_image_bytes("PNG", 200, 150)

    for _ in range(3):
        resp = client.post("/analyze", files={"file": ("img.png", payload, "image/png")})
        assert resp.status_code == 200

    assert yolo_init_count == 1
    assert ocr_init_count == 1
    assert yolo_stub.predict_calls == 3
    assert ocr_stub.predict_calls == 3
