"""Automated API tests for POST /analyze (Phase 1, Phase 2, and Phase 3 integration)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings, get_settings
from app.core.exceptions import ContextFusionError, VLMTimeoutError, VLMUnavailableError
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
) -> TestClient:
    """Create a TestClient with mocked CV, OCR, Depth, and VLM dependencies (offline)."""
    active_settings = settings or Settings()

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
    return TestClient(app)


# ---------------------------------------------------------------------------
# Phase 1 baseline validation tests (preserved with mocked models)
# ---------------------------------------------------------------------------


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
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (_StubDepthProcessor(), _StubDepthModel())
        ),
        vlm_service=VLMService(settings=Settings(), provider=_StubVLMProvider()),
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
    client = _build_test_client(settings=Settings(vlm_enabled=False))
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
