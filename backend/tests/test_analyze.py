"""Automated API tests for POST /analyze (Phase 1, Phase 2, and Phase 3 integration)."""

from __future__ import annotations

import asyncio
import io
import threading
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.core.exceptions import (
    ContextFusionError,
    VLMError,
    VLMResponseError,
    VLMTimeoutError,
    VLMUnavailableError,
)
from app.main import create_app
from app.modules.context_fusion import ContextFusion
from app.modules.depth_estimation import DepthEstimator
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.modules.vlm import BaseVLMProvider
from app.schemas.response import AnalyzeResponse
from app.services.vlm_service import VLMService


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


@dataclass
class _StubDepthOutput:
    predicted_depth: torch.Tensor


class _StubDepthProcessor:
    def __call__(self, images: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"pixel_values": torch.zeros((1, 3, 64, 64), dtype=torch.float32)}


class _StubDepthModel:
    def __init__(
        self,
        depth_tensor: torch.Tensor | None = None,
        raise_on_forward: Exception | None = None,
    ) -> None:
        self._depth_tensor = depth_tensor
        self._raise_on_forward = raise_on_forward
        self.forward_calls = 0

    def to(self, device: str) -> _StubDepthModel:
        return self

    def eval(self) -> _StubDepthModel:
        return self

    def __call__(self, **kwargs: Any) -> _StubDepthOutput:
        self.forward_calls += 1
        if self._raise_on_forward is not None:
            raise self._raise_on_forward
        if self._depth_tensor is not None:
            return _StubDepthOutput(predicted_depth=self._depth_tensor)
        # Left side closer (8.0), right side farther (1.0)
        grad = torch.linspace(8.0, 1.0, steps=64).repeat(64, 1).unsqueeze(0)
        return _StubDepthOutput(predicted_depth=grad)


class _StubVLMProvider(BaseVLMProvider):
    def __init__(
        self,
        description: str = "A scene is visible in the image frame.",
        raise_exc: Exception | None = None,
    ) -> None:
        self._description = description
        self._raise_exc = raise_exc
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return "moondream:latest"

    def generate_description(
        self, *, image_bytes: bytes, system_prompt: str, user_prompt: str
    ) -> str:
        self.calls += 1
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._description


def _build_test_client(
    *,
    settings: Settings | None = None,
    yolo_model: Any | None = None,
    ocr_engine: Any | None = None,
    depth_model: Any | None = None,
    context_fusion: ContextFusion | None = None,
    vlm_provider: BaseVLMProvider | None = None,
    yolo_init_error: Exception | None = None,
    ocr_init_error: Exception | None = None,
    depth_init_error: Exception | None = None,
    raise_server_exceptions: bool = True,
) -> TestClient:
    """Create a TestClient with mocked CV, OCR, Depth, and VLM dependencies (offline)."""
    active_settings = settings or Settings(api_dev_bypass_auth=True)

    def _yolo_factory(_: str) -> Any:
        if yolo_init_error is not None:
            raise yolo_init_error
        return yolo_model if yolo_model is not None else _StubYOLO()

    def _ocr_factory(**_: Any) -> Any:
        if ocr_init_error is not None:
            raise ocr_init_error
        return ocr_engine if ocr_engine is not None else _StubPaddleOCR()

    def _depth_factory(*_: Any) -> tuple[Any, Any]:
        if depth_init_error is not None:
            raise depth_init_error
        return (
            _StubDepthProcessor(),
            depth_model if depth_model is not None else _StubDepthModel(),
        )

    vlm_service = (
        VLMService(
            settings=active_settings,
            provider=vlm_provider if vlm_provider is not None else _StubVLMProvider(),
        )
        if active_settings.vlm_enabled
        else None
    )

    app = create_app(
        settings=active_settings,
        object_detector=ObjectDetector(settings=active_settings, model_factory=_yolo_factory),
        text_recognizer=TextRecognizer(settings=active_settings, engine_factory=_ocr_factory),
        depth_estimator=DepthEstimator(settings=active_settings, pipeline_factory=_depth_factory),
        context_fusion=context_fusion,
        vlm_service=vlm_service,
    )
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


# ---------------------------------------------------------------------------
# Phase 1 baseline validation tests (preserved with mocked models)
# ---------------------------------------------------------------------------

def test_missing_file_returns_error_response() -> None:
    client = _build_test_client()
    response = client.post("/analyze")

    assert response.status_code == 422

    body = response.json()
    assert body["status"] == "error"
    assert body["error_code"] == "validation_error"
    assert body["message"]
    assert body["request_id"]
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_unknown_route_returns_error_response() -> None:
    client = _build_test_client()
    response = client.get("/unknown-route")

    assert response.status_code == 404

    body = response.json()
    assert body["status"] == "error"
    assert body["error_code"] == "not_found"
    assert body["message"]
    assert body["request_id"]
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_unsupported_method_returns_error_response() -> None:
    client = _build_test_client()
    response = client.get("/analyze")

    assert response.status_code == 405

    body = response.json()
    assert body["status"] == "error"
    assert body["error_code"] == "method_not_allowed"
    assert body["message"]
    assert body["request_id"]
    assert response.headers["X-Request-ID"] == body["request_id"]
    assert "POST" in response.headers["Allow"]


def test_analyze_valid_jpeg_returns_actual_metadata_and_schema() -> None:
    """Verify valid JPEG upload returns actual dimensions, format, and Phase 3 schema."""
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
    assert data["analysis"]["objects"] == []
    assert data["analysis"]["recognized_text"] == []
    assert isinstance(data["analysis"]["scene_description"], str)
    assert data["analysis"]["depth"]["status"] == "success"
    assert data["analysis"]["depth"]["width"] == 320
    assert data["analysis"]["depth"]["height"] == 240
    assert data["module_status"] == {
        "object_detection": {"status": "success", "error": None},
        "ocr": {"status": "success", "error": None},
        "depth_estimation": {"status": "success", "error": None},
        "context_fusion": {"status": "success", "error": None},
        "vlm": {"status": "success", "error": None},
    }
    assert data["analysis"]["context"]["status"] == "success"
    assert data["timings_ms"]["context_fusion_ms"] >= 0.0
    assert data["timings_ms"]["vlm_ms"] >= 0.0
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


def test_analyze_unsupported_content_type_rejected(
    monkeypatch: Any,
) -> None:
    """Verify non-image content types are rejected with HTTP 415."""
    client = _build_test_client()
    async def fail_if_read(**kwargs: Any) -> bytes:
        raise AssertionError("Invalid MIME type should not be read")
    monkeypatch.setattr(
        "app.api.routes._read_upload_bounded",
        fail_if_read,
    )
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


def test_analyze_oversized_file_rejected(monkeypatch: Any) -> None:
    from app.api import routes

    client = _build_test_client(
        settings=Settings(max_upload_size_mb=1, api_dev_bypass_auth=True)
    )
    original_read = routes._read_upload_bounded

    async def check_limit(**kwargs: Any) -> bytes:
        assert kwargs["max_bytes"] == 1024 * 1024
        assert kwargs["max_mb"] == 1
        return await original_read(**kwargs)

    monkeypatch.setattr(routes, "_read_upload_bounded", check_limit)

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

def test_unhandled_error_includes_request_id_header(monkeypatch: Any) -> None:
    client = _build_test_client(
        settings=Settings(debug=False, api_dev_bypass_auth=True),
        raise_server_exceptions=False,
    )

    def fail_analysis(**kwargs: Any) -> Any:
        raise RuntimeError("Private internal failure")

    monkeypatch.setattr(
        client.app.state.analysis_service,
        "analyze_image",
        fail_analysis,
    )

    with client:
        response = client.post(
            "/analyze",
            files={
                "file": (
                    "image.png",
                    _make_image_bytes("PNG", 64, 64),
                    "image/png",
                )
            },
        )

    assert response.status_code == 500

    body = response.json()
    assert isinstance(body["request_id"], str)
    assert body["request_id"]
    assert response.headers["X-Request-ID"] == body["request_id"]
    assert body["status"] == "error"
    assert body["error_code"] == "internal_server_error"
    assert body["message"] == "An unexpected internal error occurred."
# ---------------------------------------------------------------------------
# Phase 2 & Phase 3 integration tests (YOLO11n + PaddleOCR + Depth Anything V2)
# ---------------------------------------------------------------------------


def test_analyze_all_three_modules_succeed_with_object_depth_association() -> None:
    """Verify /analyze combines YOLO, OCR, and Depth with object-relative depth."""
    yolo_stub = _StubYOLO(
        detections=[
            ([10.0, 20.0, 120.0, 300.0], 0.94, 0, "person"),  # left side -> near
            ([290.0, 40.0, 390.0, 200.0], 0.81, 56, "chair"),  # right side -> far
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

    objs = data["analysis"]["objects"]
    assert len(objs) == 2
    assert objs[0]["label"] == "person"
    assert objs[0]["relative_depth"]["category"] == "near"
    assert objs[1]["label"] == "chair"
    assert objs[1]["relative_depth"]["category"] == "far"
    assert objs[0]["relative_depth"]["value"] > objs[1]["relative_depth"]["value"]

    assert data["analysis"]["recognized_text"] == [
        {
            "text": "EXIT",
            "confidence": 0.97,
            "bounding_box": {"x1": 100, "y1": 50, "x2": 200, "y2": 95},
        }
    ]
    assert data["analysis"]["depth"]["status"] == "success"
    assert data["analysis"]["depth"]["width"] == 409
    assert data["analysis"]["depth"]["height"] == 358
    assert isinstance(data["analysis"]["scene_description"], str)
    assert len(data["analysis"]["scene_description"]) > 0
    assert data["module_status"] == {
        "object_detection": {"status": "success", "error": None},
        "ocr": {"status": "success", "error": None},
        "depth_estimation": {"status": "success", "error": None},
        "context_fusion": {"status": "success", "error": None},
        "vlm": {"status": "success", "error": None},
    }
    assert data["analysis"]["context"]["status"] == "success"
    assert len(data["analysis"]["context"]["objects"]) == 2
    assert len(data["analysis"]["context"]["relationships"]) >= 1
    assert len(data["analysis"]["context"]["scene_facts"]) >= 1
    assert data["timings_ms"]["depth_estimation_ms"] >= 0.0
    assert data["timings_ms"]["depth_postprocess_ms"] >= 0.0
    assert data["timings_ms"]["object_depth_association_ms"] >= 0.0
    assert data["timings_ms"]["context_fusion_ms"] >= 0.0
    assert data["timings_ms"]["vlm_ms"] >= 0.0


def test_analyze_yolo_failure_while_ocr_and_depth_succeed() -> None:
    """Verify OCR and depth still succeed when YOLO fails."""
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
    assert data["analysis"]["depth"]["status"] == "success"
    assert data["module_status"]["object_detection"]["status"] == "error"
    det_err = data["module_status"]["object_detection"]["error"]
    assert det_err is not None and "C:\\secret" not in det_err
    assert data["module_status"]["ocr"] == {"status": "success", "error": None}
    assert data["module_status"]["depth_estimation"] == {"status": "success", "error": None}


def test_analyze_ocr_failure_while_yolo_and_depth_succeed() -> None:
    """Verify YOLO and depth still succeed and associate depth when OCR fails."""
    yolo_stub = _StubYOLO(
        detections=[([20.0, 30.0, 100.0, 200.0], 0.89, 56, "chair")]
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
    assert data["analysis"]["objects"][0]["relative_depth"] is not None
    assert data["analysis"]["recognized_text"] == []
    assert data["analysis"]["depth"]["status"] == "success"
    assert data["module_status"]["object_detection"] == {"status": "success", "error": None}
    assert data["module_status"]["ocr"]["status"] == "error"
    ocr_err = data["module_status"]["ocr"]["error"]
    assert ocr_err is not None and "C:\\internal" not in ocr_err
    assert data["module_status"]["depth_estimation"] == {"status": "success", "error": None}


def test_analyze_depth_failure_retains_yolo_and_ocr_results() -> None:
    """Verify YOLO and OCR results remain intact with relative_depth=None when depth fails."""
    yolo_stub = _StubYOLO(
        detections=[([50.0, 60.0, 180.0, 220.0], 0.91, 0, "person")]
    )
    ocr_stub = _StubPaddleOCR(
        texts=["EXIT"],
        scores=[0.96],
        boxes=[[10, 10, 80, 40]],
    )
    depth_stub = _StubDepthModel(
        raise_on_forward=RuntimeError(r"C:\secret\hf_cache\depth.safetensors error")
    )
    client = _build_test_client(
        yolo_model=yolo_stub,
        ocr_engine=ocr_stub,
        depth_model=depth_stub,
    )
    payload = _make_image_bytes("JPEG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("hallway.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "partial_success"
    assert len(data["analysis"]["objects"]) == 1
    assert data["analysis"]["objects"][0]["label"] == "person"
    assert data["analysis"]["objects"][0]["relative_depth"] is None
    assert len(data["analysis"]["recognized_text"]) == 1
    assert data["analysis"]["depth"] is None
    assert data["module_status"]["depth_estimation"]["status"] == "error"
    depth_err = data["module_status"]["depth_estimation"]["error"]
    assert depth_err is not None and "C:\\secret" not in depth_err


def test_analyze_all_three_modules_fail_does_not_report_success() -> None:
    """Verify all upstream modules failing produces partial_success when fusion succeeds."""
    client = _build_test_client(
        yolo_init_error=OSError("Failed to load weights"),
        ocr_init_error=OSError("Failed to load OCR"),
        depth_init_error=OSError("Failed to load depth"),
    )
    payload = _make_image_bytes("JPEG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("test.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "partial_success"
    assert data["analysis"]["objects"] == []
    assert data["analysis"]["recognized_text"] == []
    assert data["analysis"]["depth"] is None
    assert data["analysis"]["context"]["status"] == "success"
    assert data["module_status"]["object_detection"]["status"] == "error"
    assert data["module_status"]["ocr"]["status"] == "error"
    assert data["module_status"]["depth_estimation"]["status"] == "error"
    assert data["module_status"]["context_fusion"]["status"] == "success"


def test_analyze_context_fusion_failure_preserves_upstream_outputs() -> None:
    """Verify context fusion failure returns partial_success without losing CV/OCR/depth."""

    class _CrashingFusion(ContextFusion):
        def fuse(self, **kwargs: Any) -> dict[str, Any]:
            raise ContextFusionError(r"C:\secret\fusion.py error")

    yolo_stub = _StubYOLO(
        detections=[([10.0, 20.0, 120.0, 200.0], 0.92, 0, "person")]
    )
    ocr_stub = _StubPaddleOCR(
        texts=["EXIT"],
        scores=[0.98],
        boxes=[[20, 30, 90, 60]],
    )
    client = _build_test_client(
        yolo_model=yolo_stub,
        ocr_engine=ocr_stub,
        context_fusion=_CrashingFusion(),
    )
    payload = _make_image_bytes("PNG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("scene.png", payload, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "partial_success"
    assert len(data["analysis"]["objects"]) == 1
    assert len(data["analysis"]["recognized_text"]) == 1
    assert data["analysis"]["depth"]["status"] == "success"
    assert data["analysis"]["context"] is None
    assert data["module_status"]["context_fusion"]["status"] == "error"
    err = data["module_status"]["context_fusion"]["error"]
    assert err is not None and "C:\\secret" not in err


def test_models_are_initialized_once_and_reused_across_requests() -> None:
    """Verify YOLO, PaddleOCR, and Depth models initialize once and reuse across calls."""
    yolo_init_count = 0
    ocr_init_count = 0
    depth_init_count = 0
    yolo_stub = _StubYOLO()
    ocr_stub = _StubPaddleOCR()
    depth_stub = _StubDepthModel()

    def _yolo_factory(_: str) -> Any:
        nonlocal yolo_init_count
        yolo_init_count += 1
        return yolo_stub

    def _ocr_factory(**_: Any) -> Any:
        nonlocal ocr_init_count
        ocr_init_count += 1
        return ocr_stub

    def _depth_factory(*_: Any) -> tuple[Any, Any]:
        nonlocal depth_init_count
        depth_init_count += 1
        return _StubDepthProcessor(), depth_stub

    app = create_app(
        settings=Settings(api_dev_bypass_auth=True),
        object_detector=ObjectDetector(model_factory=_yolo_factory),
        text_recognizer=TextRecognizer(engine_factory=_ocr_factory),
        depth_estimator=DepthEstimator(pipeline_factory=_depth_factory),
        vlm_service=VLMService(settings=Settings(), provider=_StubVLMProvider()),
    )
    client = TestClient(app)
    payload = _make_image_bytes("PNG", 200, 150)

    for _ in range(3):
        resp = client.post("/analyze", files={"file": ("img.png", payload, "image/png")})
        assert resp.status_code == 200

    assert yolo_init_count == 1
    assert ocr_init_count == 1
    assert depth_init_count == 1
    assert yolo_stub.predict_calls == 3
    assert ocr_stub.predict_calls == 3
    assert depth_stub.forward_calls == 3


def test_analyze_vlm_disabled_returns_success_with_null_description() -> None:
    """Verify VLM_ENABLED=false keeps pipeline working and sets vlm status='disabled'."""
    client = _build_test_client(
        settings=Settings(vlm_enabled=False, api_dev_bypass_auth=True)
    )
    payload = _make_image_bytes("PNG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("scene.png", payload, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "success"
    assert data["analysis"]["scene_description"] is None
    assert data["module_status"]["vlm"] == {"status": "disabled", "error": None}
    assert data["timings_ms"]["vlm_ms"] is None


def test_analyze_vlm_failure_preserves_all_upstream_results() -> None:
    """Verify VLM failure returns partial_success without losing YOLO, OCR, depth, or context."""
    yolo_stub = _StubYOLO(
        detections=[([10.0, 20.0, 120.0, 200.0], 0.92, 0, "person")]
    )
    ocr_stub = _StubPaddleOCR(
        texts=["EXIT"],
        scores=[0.98],
        boxes=[[20, 30, 90, 60]],
    )
    failing_vlm = _StubVLMProvider(raise_exc=VLMUnavailableError("VLM service is unavailable."))
    client = _build_test_client(
        yolo_model=yolo_stub,
        ocr_engine=ocr_stub,
        vlm_provider=failing_vlm,
    )
    payload = _make_image_bytes("JPEG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("scene.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "partial_success"
    assert data["analysis"]["scene_description"] is None
    assert len(data["analysis"]["objects"]) == 1
    assert len(data["analysis"]["recognized_text"]) == 1
    assert data["analysis"]["depth"]["status"] == "success"
    assert data["analysis"]["context"]["status"] == "success"
    assert data["module_status"]["vlm"]["status"] == "error"
    assert data["module_status"]["vlm"]["error"] == "VLM service is unavailable."


def test_analyze_vlm_timeout_returns_partial_success() -> None:
    """Verify VLM timeout returns partial_success with sanitized timeout error."""
    failing_vlm = _StubVLMProvider(raise_exc=VLMTimeoutError("VLM request timed out."))
    client = _build_test_client(vlm_provider=failing_vlm)
    payload = _make_image_bytes("PNG", 200, 150)

    response = client.post(
        "/analyze",
        files={"file": ("scene.png", payload, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)
    assert data["status"] == "partial_success"
    assert data["analysis"]["scene_description"] is None
    assert data["module_status"]["vlm"]["status"] == "error"
    assert "timed out" in data["module_status"]["vlm"]["error"].lower()


# ---------------------------------------------------------------------------
# Backend hardening sprint regression tests (Tasks A-F)
# ---------------------------------------------------------------------------


def test_analyze_unexpected_context_fusion_exception_preserves_upstream_and_runs_vlm() -> None:
    """Unexpected ContextFusion errors must degrade gracefully and still allow VLM execution."""

    class _UnexpectedFusionCrash(ContextFusion):
        def fuse(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError(r"C:\secret\unexpected crash")

    yolo_stub = _StubYOLO(
        detections=[([10.0, 20.0, 120.0, 200.0], 0.92, 0, "person")]
    )
    ocr_stub = _StubPaddleOCR(
        texts=["EXIT"],
        scores=[0.98],
        boxes=[[20, 30, 90, 60]],
    )
    vlm_stub = _StubVLMProvider(description="A person is visible near an EXIT sign.")
    client = _build_test_client(
        yolo_model=yolo_stub,
        ocr_engine=ocr_stub,
        context_fusion=_UnexpectedFusionCrash(),
        vlm_provider=vlm_stub,
    )
    payload = _make_image_bytes("PNG", 320, 240)

    response = client.post(
        "/analyze",
        files={"file": ("scene.png", payload, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)

    assert data["status"] == "partial_success"
    assert len(data["analysis"]["objects"]) == 1
    assert len(data["analysis"]["recognized_text"]) == 1
    assert data["analysis"]["depth"]["status"] == "success"
    assert data["analysis"]["context"] is None
    assert data["module_status"]["context_fusion"] == {
        "status": "error",
        "error": "Context fusion module failed during processing.",
    }
    assert vlm_stub.calls == 1
    assert data["module_status"]["vlm"] == {"status": "success", "error": None}
    assert data["analysis"]["scene_description"] == "A person is visible near an EXIT sign."


def test_analyze_vlm_errors_are_sanitized_without_leaking_internals() -> None:
    """All VLM failure classes must return stable, sanitized messages without leaking details."""
    cases = [
        (
            VLMUnavailableError("http://10.0.0.5:11434/api/chat secret_token=abc123"),
            "VLM service is unavailable.",
        ),
        (
            VLMTimeoutError("Read timed out from http://internal-host:11434"),
            "VLM scene description request timed out.",
        ),
        (
            VLMResponseError("Malformed payload with secret=xyz"),
            "VLM service returned an invalid response.",
        ),
        (
            VLMError(r"C:\secret\prompt.txt leaked"),
            "VLM scene description failed during processing.",
        ),
        (
            RuntimeError("unexpected exception /var/run/secret"),
            "VLM scene description failed during processing.",
        ),
    ]
    payload = _make_image_bytes("PNG", 200, 150)

    for exc, expected_error in cases:
        client = _build_test_client(vlm_provider=_StubVLMProvider(raise_exc=exc))
        response = client.post(
            "/analyze",
            files={"file": ("scene.png", payload, "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        AnalyzeResponse.model_validate(data)
        assert data["status"] == "partial_success"
        assert data["analysis"]["scene_description"] is None
        assert data["module_status"]["vlm"] == {
            "status": "error",
            "error": expected_error,
        }


def test_analyze_vlm_coordinate_response_recovers_via_fallback_retry() -> None:
    """Coordinate-only primary output recovers via a single fallback caption retry in /analyze."""

    class _FallbackVLMProvider(BaseVLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def provider_name(self) -> str:
            return "ollama"

        @property
        def model_name(self) -> str:
            return "moondream:latest"

        def generate_description(
            self, *, image_bytes: bytes, system_prompt: str, user_prompt: str
        ) -> str:
            self.calls += 1
            if self.calls == 1:
                return "[0.12, 0.3, 1.0, 0.86]"
            return "A bus is parked on a city street with pedestrians nearby."

    provider = _FallbackVLMProvider()
    client = _build_test_client(vlm_provider=provider)
    payload = _make_image_bytes("PNG", 200, 150)

    response = client.post(
        "/analyze",
        files={"file": ("scene.png", payload, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    AnalyzeResponse.model_validate(data)
    assert provider.calls == 2
    assert data["status"] == "success"
    assert data["module_status"]["vlm"] == {"status": "success", "error": None}
    assert data["analysis"]["scene_description"] == (
        "A bus is parked on a city street with pedestrians nearby."
    )


def test_analyze_image_dimension_and_pixel_limits_enforced() -> None:
    """Explicit width, height, and pixel caps reject oversized images before decoding."""
    custom_settings = Settings(
        max_image_width=200,
        max_image_height=150,
        max_image_pixels=20_000,
        api_dev_bypass_auth=True,
    )
    client = _build_test_client(settings=custom_settings)

    # Boundary exact fit: 200 * 100 = 20,000 pixels -> allowed
    ok_payload = _make_image_bytes("PNG", 200, 100)
    ok_resp = client.post(
        "/analyze",
        files={"file": ("ok.png", ok_payload, "image/png")},
    )
    assert ok_resp.status_code == 200

    # Exceeds width (201 > 200) even though pixels < 20,000
    wide_payload = _make_image_bytes("PNG", 201, 50)
    wide_resp = client.post(
        "/analyze",
        files={"file": ("wide.png", wide_payload, "image/png")},
    )
    assert wide_resp.status_code == 400
    assert wide_resp.json()["error_code"] == "image_dimensions_exceeded"

    # Exceeds height (151 > 150) even though pixels < 20,000
    tall_payload = _make_image_bytes("PNG", 50, 151)
    tall_resp = client.post(
        "/analyze",
        files={"file": ("tall.png", tall_payload, "image/png")},
    )
    assert tall_resp.status_code == 400
    assert tall_resp.json()["error_code"] == "image_dimensions_exceeded"

    # Exceeds pixel count (180 * 140 = 25,200 > 20,000) while width/height individually pass
    dense_payload = _make_image_bytes("PNG", 180, 140)
    dense_resp = client.post(
        "/analyze",
        files={"file": ("dense.png", dense_payload, "image/png")},
    )
    assert dense_resp.status_code == 400
    assert dense_resp.json()["error_code"] == "image_dimensions_exceeded"

    # Default 8192 width guard rejects ultra-wide image with tiny byte size
    default_client = _build_test_client()
    default_wide = _make_image_bytes("PNG", 8200, 8)
    default_resp = default_client.post(
        "/analyze",
        files={"file": ("ultra_wide.png", default_wide, "image/png")},
    )
    assert default_resp.status_code == 400
    assert default_resp.json()["error_code"] == "image_dimensions_exceeded"


def test_health_remains_responsive_while_analyze_executes_in_threadpool() -> None:
    """Blocking synchronous analysis in /analyze must not block GET /health on the event loop."""
    started = threading.Event()
    release = threading.Event()

    class _BlockingYOLO(_StubYOLO):
        def predict(self, **kwargs: Any) -> list[_StubYoloResult]:
            started.set()
            assert release.wait(timeout=5.0), "Timed out waiting for test release signal"
            return super().predict(**kwargs)

    app = create_app(
        settings=Settings(
            max_concurrent_analyses=1,
            analysis_queue_timeout_seconds=0.0,
            api_dev_bypass_auth=True,
        ),
        object_detector=ObjectDetector(model_factory=lambda _: _BlockingYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _StubPaddleOCR()),
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel())
        ),
        vlm_service=VLMService(settings=Settings(), provider=_StubVLMProvider()),
    )
    payload = _make_image_bytes("PNG", 120, 90)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            analyze_task = asyncio.create_task(
                client.post(
                    "/analyze",
                    files={"file": ("slow.png", payload, "image/png")},
                )
            )
            entered = await asyncio.to_thread(started.wait, 5.0)
            assert entered, "Analysis did not enter worker thread"

            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "healthy"

            release.set()
            analyze_resp = await analyze_task
            assert analyze_resp.status_code == 200

    asyncio.run(_scenario())


def test_bounded_concurrency_rejects_excess_and_releases_on_success_and_failure() -> None:
    """Process-local concurrency limit enforces cap, keeps /health responsive, and releases permits."""
    started = threading.Event()
    release = threading.Event()
    should_fail = False

    class _ControlledYOLO(_StubYOLO):
        def predict(self, **kwargs: Any) -> list[_StubYoloResult]:
            started.set()
            assert release.wait(timeout=5.0), "Timed out waiting for release"
            if should_fail:
                raise RuntimeError("Injected inference crash")
            return super().predict(**kwargs)

    app = create_app(
        settings=Settings(
            max_concurrent_analyses=1,
            analysis_queue_timeout_seconds=0.0,
            api_dev_bypass_auth=True,
        ),
        object_detector=ObjectDetector(model_factory=lambda _: _ControlledYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _StubPaddleOCR()),
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel())
        ),
        vlm_service=VLMService(settings=Settings(), provider=_StubVLMProvider()),
    )
    payload = _make_image_bytes("PNG", 120, 90)

    async def _scenario() -> None:
        nonlocal should_fail
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Occupy sole concurrency slot (with failure injected to test failure release too)
            should_fail = True
            first_task = asyncio.create_task(
                client.post("/analyze", files={"file": ("first.png", payload, "image/png")})
            )
            assert await asyncio.to_thread(started.wait, 5.0)

            # 2. Second /analyze exceeds capacity -> 503 service_busy with Retry-After, while /health returns 200
            busy_resp = await client.post(
                "/analyze",
                files={"file": ("busy.png", payload, "image/png")},
            )
            assert busy_resp.status_code == 503
            assert busy_resp.json()["error_code"] == "service_busy"
            assert busy_resp.headers.get("Retry-After") == "1"
            assert "X-Request-ID" in busy_resp.headers

            health_resp = await client.get("/health")
            assert health_resp.status_code == 200

            # 3. Release first (failing) request -> slot must be released
            release.set()
            first_resp = await first_task
            assert first_resp.status_code == 200
            assert first_resp.json()["status"] == "partial_success"
            assert app.state.analysis_limiter.active_count == 0

            # 4. Subsequent request succeeds after prior failure released capacity
            should_fail = False
            next_resp = await client.post(
                "/analyze",
                files={"file": ("after_fail.png", payload, "image/png")},
            )
            assert next_resp.status_code == 200
            assert next_resp.json()["status"] == "success"
            assert app.state.analysis_limiter.active_count == 0

    asyncio.run(_scenario())


def test_bounded_concurrency_allows_configured_parallel_slots() -> None:
    """Configured max_concurrent_analyses=2 permits two concurrent analyses and rejects the third."""
    both_started = threading.Barrier(2, timeout=5.0)
    two_ready = threading.Event()
    release = threading.Event()
    active_lock = threading.Lock()
    active_in_yolo = 0
    max_observed = 0

    class _ParallelProbeYOLO(_StubYOLO):
        def predict(self, **kwargs: Any) -> list[_StubYoloResult]:
            nonlocal active_in_yolo, max_observed
            with active_lock:
                active_in_yolo += 1
                max_observed = max(max_observed, active_in_yolo)
            if both_started.wait() == 0:
                two_ready.set()
            assert release.wait(timeout=5.0)
            with active_lock:
                active_in_yolo -= 1
            return super().predict(**kwargs)

    app = create_app(
        settings=Settings(
            max_concurrent_analyses=2,
            analysis_queue_timeout_seconds=0.05,
            api_dev_bypass_auth=True,
        ),
        object_detector=ObjectDetector(model_factory=lambda _: _ParallelProbeYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _StubPaddleOCR()),
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel())
        ),
        vlm_service=VLMService(settings=Settings(), provider=_StubVLMProvider()),
    )
    payload = _make_image_bytes("PNG", 120, 90)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            t1 = asyncio.create_task(
                client.post("/analyze", files={"file": ("one.png", payload, "image/png")})
            )
            t2 = asyncio.create_task(
                client.post("/analyze", files={"file": ("two.png", payload, "image/png")})
            )

            assert await asyncio.to_thread(two_ready.wait, 5.0)

            third_resp = await client.post(
                "/analyze",
                files={"file": ("three.png", payload, "image/png")},
            )
            assert third_resp.status_code == 503
            assert third_resp.json()["error_code"] == "service_busy"

            release.set()
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert max_observed == 2
            assert app.state.analysis_limiter.active_count == 0

    asyncio.run(_scenario())


def test_service_busy_retry_after_header_for_default_timeout_and_absent_on_400(
    monkeypatch: Any,
) -> None:
    """Default 5s queue timeout emits Retry-After: 5 on 503 while 400 omits Retry-After."""
    import app.core.concurrency as concurrency_mod

    settings = Settings(api_dev_bypass_auth=True)
    assert settings.analysis_queue_timeout_seconds == 5.0

    async def _immediate_timeout(coro: Any, timeout: float | None = None) -> Any:
        coro.close()
        raise TimeoutError

    monkeypatch.setattr(concurrency_mod.asyncio, "wait_for", _immediate_timeout)

    app = create_app(
        settings=settings,
        object_detector=ObjectDetector(model_factory=lambda _: _StubYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _StubPaddleOCR()),
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel())
        ),
        vlm_service=VLMService(settings=settings, provider=_StubVLMProvider()),
    )
    client = TestClient(app)

    busy_resp = client.post(
        "/analyze",
        files={"file": ("busy.png", _make_image_bytes("PNG", 64, 64), "image/png")},
    )
    assert busy_resp.status_code == 503
    assert busy_resp.headers.get("Retry-After") == "5"
    assert "X-Request-ID" in busy_resp.headers
    busy_body = busy_resp.json()
    assert busy_body["status"] == "error"
    assert busy_body["error_code"] == "service_busy"
    assert busy_body["request_id"] == busy_resp.headers["X-Request-ID"]

    monkeypatch.undo()
    bad_resp = client.post(
        "/analyze",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert bad_resp.status_code == 400
    assert "Retry-After" not in bad_resp.headers


def test_queued_request_waits_while_health_responds_and_succeeds_after_release() -> None:
    """Queued request waits asynchronously, /health responds, and slot passes cleanly on release."""
    first_started = threading.Event()
    first_release = threading.Event()
    second_started = threading.Event()
    call_lock = threading.Lock()
    call_count = 0

    class _SequentialQueueYOLO(_StubYOLO):
        def predict(self, **kwargs: Any) -> list[_StubYoloResult]:
            nonlocal call_count
            with call_lock:
                call_count += 1
                current = call_count
            if current == 1:
                first_started.set()
                assert first_release.wait(timeout=5.0), "Timed out waiting to release first call"
            elif current == 2:
                second_started.set()
            return super().predict(**kwargs)

    app = create_app(
        settings=Settings(
            max_concurrent_analyses=1,
            analysis_queue_timeout_seconds=5.0,
            api_dev_bypass_auth=True,
        ),
        object_detector=ObjectDetector(model_factory=lambda _: _SequentialQueueYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _StubPaddleOCR()),
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel())
        ),
        vlm_service=VLMService(settings=Settings(), provider=_StubVLMProvider()),
    )
    payload = _make_image_bytes("PNG", 120, 90)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. First request acquires the sole concurrency slot
            first_task = asyncio.create_task(
                client.post("/analyze", files={"file": ("first.png", payload, "image/png")})
            )
            assert await asyncio.to_thread(first_started.wait, 5.0)

            # 2. Second request enters acquire_slot and waits asynchronously
            second_task = asyncio.create_task(
                client.post("/analyze", files={"file": ("second.png", payload, "image/png")})
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not second_task.done()

            # 3. /health responds immediately while first runs and second waits
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "healthy"

            # 4. First finishes and releases the slot -> second acquires and succeeds
            first_release.set()
            r1, r2 = await asyncio.gather(first_task, second_task)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert second_started.is_set()
            assert call_count == 2
            assert app.state.analysis_limiter.active_count == 0

    asyncio.run(_scenario())


def test_fastapi_lifespan_initializes_and_cleans_up_limiter_and_vlm() -> None:
    """FastAPI lifespan initializes limiter on startup and closes limiter + VLM on shutdown."""

    class _ClosableVLMProvider(_StubVLMProvider):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    vlm_provider = _ClosableVLMProvider()
    app = create_app(
        settings=Settings(
            max_concurrent_analyses=1,
            analysis_queue_timeout_seconds=5.0,
            api_dev_bypass_auth=True,
        ),
        object_detector=ObjectDetector(model_factory=lambda _: _StubYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _StubPaddleOCR()),
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel())
        ),
        vlm_service=VLMService(settings=Settings(), provider=vlm_provider),
    )

    assert app.state.analysis_limiter._semaphore is None
    assert not vlm_provider.closed

    with TestClient(app) as client:
        assert app.state.analysis_limiter._semaphore is not None
        assert app.state.analysis_limiter._bound_loop is not None
        assert not vlm_provider.closed

        resp = client.get("/health")
        assert resp.status_code == 200

    assert app.state.analysis_limiter._semaphore is None
    assert app.state.analysis_limiter._bound_loop is None
    assert app.state.analysis_limiter.active_count == 0
    assert vlm_provider.closed

def test_analyze_depth_association_failure_preserves_outputs(
    monkeypatch: Any, caplog: Any,
) -> None:
    def fail_association(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Injected depth association failure")

    monkeypatch.setattr(
        "app.services.analysis_service.associate_objects_with_depth",
        fail_association,
    )

    client = _build_test_client(
        yolo_model=_StubYOLO(
            detections=[([10, 10, 50, 50], 0.9, 0, "person")]
        ),
        ocr_engine=_StubPaddleOCR(
            texts=["EXIT"],
            scores=[0.95],
            boxes=[[10, 10, 50, 30]],
        ),
    )

    import logging

    service_logger = logging.getLogger("visionassist.service")
    service_logger.addHandler(caplog.handler)
    monkeypatch.setattr(service_logger, "propagate", False)

    try:
        response = client.post(
            "/analyze",
            files={"file": ("test.png", _make_image_bytes("PNG", 120, 90), "image/png")},
        )
    finally:
        service_logger.removeHandler(caplog.handler)

    assert response.status_code == 200
    body = response.json()
    analysis = body["analysis"]

    assert len(analysis["objects"]) == 1
    assert analysis["objects"][0]["label"] == "person"
    assert analysis["objects"][0]["confidence"] == 0.9
    assert analysis["objects"][0]["relative_depth"] is None
    assert analysis["recognized_text"][0]["text"] == "EXIT"
    assert analysis["depth"]["status"] == "success"

    for module in ("object_detection", "ocr", "depth_estimation"):
        assert body["module_status"][module]["status"] == "success"

    assert any(
        record.getMessage() == "Unexpected error in object depth association"
        and getattr(record, "request_id", None) == body["request_id"]
        for record in caplog.records
    )


def test_analyze_malformed_detection_preserves_valid_objects(
    monkeypatch: Any,
) -> None:
    def malformed_association(objects: Any, *args: Any, **kwargs: Any) -> list:
        return [
            *objects,
            {
                "label": "invalid",
                "confidence": "invalid",
                "bounding_box": {},
            },
        ]

    monkeypatch.setattr(
        "app.services.analysis_service.associate_objects_with_depth",
        malformed_association,
    )

    client = _build_test_client(
        yolo_model=_StubYOLO(
            detections=[([10, 10, 50, 50], 0.9, 0, "person")]
        ),
    )

    response = client.post(
        "/analyze",
        files={"file": ("test.png", _make_image_bytes("PNG", 120, 90), "image/png")},
    )

    assert response.status_code == 200
    objects = response.json()["analysis"]["objects"]
    assert len(objects) == 1
    assert objects[0]["label"] == "person"


def test_invalid_uploads_rejected_while_limiter_occupied() -> None:
    settings = Settings(
        max_upload_size_mb=1,
        max_concurrent_analyses=1,
        analysis_queue_timeout_seconds=0.0,
        api_dev_bypass_auth=True,
    )
    app = _build_test_client(settings=settings).app

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            async with app.state.analysis_limiter.acquire_slot():
                cases = [
                    (b"hello", "text/plain", 415, "unsupported_media_type"),
                    (b"corrupted", "image/png", 400, "invalid_image"),
                    (b"", "image/png", 400, "empty_file"),
                    (b"0" * (1024 * 1024 + 1), "image/png", 413, "payload_too_large"),
                ]

                for payload, mime, status, error_code in cases:
                    response = await client.post(
                        "/analyze",
                        files={"file": ("test.png", payload, mime)},
                    )
                    assert response.status_code == status
                    body = response.json()
                    assert body["status"] == "error"
                    assert body["error_code"] == error_code
                    assert body["request_id"] == response.headers["X-Request-ID"]
                    assert "Retry-After" not in response.headers

                valid = await client.post(
                    "/analyze",
                    files={
                        "file": (
                            "valid.png",
                            _make_image_bytes("PNG", 64, 64),
                            "image/png",
                        )
                    },
                )
                assert valid.status_code == 503
                assert app.state.analysis_limiter.active_count == 1

            assert app.state.analysis_limiter.active_count == 0

    asyncio.run(scenario())
