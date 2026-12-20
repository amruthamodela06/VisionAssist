"""Unit tests for the PaddleOCR text recognition module (no network/weights required)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from app.core.config import Settings
from app.core.exceptions import OCRError
from app.modules.ocr import TextRecognizer


class _FakePaddleOCR:
    def __init__(self, responses: list[list[dict[str, Any]]] | None = None) -> None:
        self.calls: list[tuple[int, ...]] = []
        self._responses = responses or []
        self._call_index = 0

    def predict(self, image: np.ndarray) -> list[dict[str, Any]]:
        self.calls.append(image.shape)
        if not self._responses:
            return []
        idx = min(self._call_index, len(self._responses) - 1)
        self._call_index += 1
        return self._responses[idx]


def test_ocr_initializes_once_and_reuses_engine() -> None:
    """Verify load_model initializes PaddleOCR only once across multiple calls."""
    factory_kwargs: list[dict[str, Any]] = []
    fake_engine = _FakePaddleOCR(
        responses=[
            [
                {
                    "rec_texts": ["EXIT"],
                    "rec_scores": [0.97],
                    "rec_boxes": np.array([[100, 50, 200, 95]]),
                }
            ]
        ]
    )

    def _factory(**kwargs: Any) -> _FakePaddleOCR:
        factory_kwargs.append(kwargs)
        return fake_engine

    recognizer = TextRecognizer(language="en", engine_factory=_factory)
    assert recognizer.is_loaded is False

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    recognizer.recognize(img)
    recognizer.recognize(img)

    assert recognizer.is_loaded is True
    assert recognizer.init_time_ms is not None and recognizer.init_time_ms >= 0.0
    assert recognizer.last_inference_time_ms is not None
    assert len(factory_kwargs) == 1
    assert len(fake_engine.calls) == 2


def test_ocr_successful_single_and_multiple_text_regions() -> None:
    """Verify single and multiple text detections normalize into expected schema."""
    fake_engine = _FakePaddleOCR(
        responses=[
            [
                {
                    "rec_texts": ["EXIT", "PUSH"],
                    "rec_scores": [0.97345, 0.89123],
                    "rec_boxes": np.array([[100, 50, 200, 95], [10, 140, 120, 185]]),
                }
            ]
        ]
    )
    recognizer = TextRecognizer(engine_factory=lambda **_: fake_engine)
    img = np.zeros((300, 400, 3), dtype=np.uint8)

    result = recognizer.recognize(img)

    assert result == [
        {
            "text": "EXIT",
            "confidence": 0.9735,
            "bounding_box": {"x1": 100, "y1": 50, "x2": 200, "y2": 95},
        },
        {
            "text": "PUSH",
            "confidence": 0.8912,
            "bounding_box": {"x1": 10, "y1": 140, "x2": 120, "y2": 185},
        },
    ]


def test_ocr_empty_result_returns_empty_list() -> None:
    """Verify images with no readable text return an empty list."""
    fake_engine = _FakePaddleOCR(
        responses=[[{"rec_texts": [], "rec_scores": [], "rec_boxes": np.array([])}]]
    )
    recognizer = TextRecognizer(engine_factory=lambda **_: fake_engine)
    img = np.zeros((200, 200, 3), dtype=np.uint8)

    assert recognizer.recognize(img) == []


def test_ocr_bounding_box_normalization_from_polygons_and_clamping() -> None:
    """Verify fallback polygon conversion and coordinate clamping to image bounds."""
    fake_engine = _FakePaddleOCR(
        responses=[
            [
                {
                    "rec_texts": ["STAIRS"],
                    "rec_scores": [0.92],
                    "rec_boxes": np.array([]),
                    "rec_polys": [
                        np.array([[-5, 10], [340, 12], [335, 260], [-2, 255]])
                    ],
                }
            ]
        ]
    )
    recognizer = TextRecognizer(engine_factory=lambda **_: fake_engine)
    img = np.zeros((240, 320, 3), dtype=np.uint8)

    result = recognizer.recognize(img)
    assert result == [
        {
            "text": "STAIRS",
            "confidence": 0.92,
            "bounding_box": {"x1": 0, "y1": 10, "x2": 320, "y2": 240},
        }
    ]


def test_ocr_cpu_configuration_and_language_passed_to_factory() -> None:
    """Verify CPU-only device, language, and MKLDNN settings are passed cleanly."""
    captured: list[dict[str, Any]] = []
    fake_engine = _FakePaddleOCR(responses=[[]])

    def _factory(**kwargs: Any) -> _FakePaddleOCR:
        captured.append(kwargs)
        return fake_engine

    settings = Settings(ocr_language="en", ocr_device="cpu", ocr_enable_mkldnn=False)
    recognizer = TextRecognizer(settings=settings, engine_factory=_factory)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    recognizer.recognize(img)

    assert recognizer.device == "cpu"
    assert recognizer.language == "en"
    assert captured[0]["device"] == "cpu"
    assert captured[0]["lang"] == "en"
    assert captured[0]["enable_mkldnn"] is False

    with pytest.raises(ValueError):
        TextRecognizer(device="gpu", engine_factory=_factory)


def test_ocr_initialization_failure_raises_domain_error() -> None:
    """Verify OCR initialization failures raise OCRError."""

    def _failing_factory(**kwargs: Any) -> Any:
        raise RuntimeError("Missing model files")

    recognizer = TextRecognizer(engine_factory=_failing_factory)
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(OCRError, match="Failed to initialize"):
        recognizer.recognize(img)
    assert recognizer.is_loaded is False


def test_ocr_inference_failure_raises_domain_error() -> None:
    """Verify OCR runtime failures raise OCRError."""

    class _CrashingOCR:
        def predict(self, image: np.ndarray) -> Any:
            raise RuntimeError("Inference crashed")

    recognizer = TextRecognizer(engine_factory=lambda **_: _CrashingOCR())
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(OCRError, match="inference failed"):
        recognizer.recognize(img)


def test_ocr_invalid_image_input_raises_domain_error() -> None:
    """Verify invalid image input is rejected before inference."""
    recognizer = TextRecognizer(engine_factory=lambda **_: _FakePaddleOCR())
    with pytest.raises(OCRError, match="Invalid image"):
        recognizer.recognize(np.array([]))


# --- BUG-020 (#81): malformed predictions map to OCRError ----------------------


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Non-numeric score -> float() ValueError
        {"rec_texts": ["EXIT"], "rec_scores": ["high"], "rec_boxes": [[1, 2, 30, 40]]},
        # Non-numeric box coordinate -> float() ValueError
        {"rec_texts": ["EXIT"], "rec_scores": [0.9], "rec_boxes": [["a", "b", "c", "d"]]},
        # Box entry without len() -> TypeError
        {"rec_texts": ["EXIT"], "rec_scores": [0.9], "rec_boxes": [12345]},
    ],
    ids=["non_numeric_score", "non_numeric_box", "scalar_box"],
)
def test_malformed_ocr_predictions_raise_domain_error(bad_payload: dict[str, Any]) -> None:
    """Malformed engine output must surface as OCRError, not raw ValueError/TypeError."""
    recognizer = TextRecognizer(
        engine_factory=lambda **_: _FakePaddleOCR(responses=[[bad_payload]])
    )
    with pytest.raises(OCRError, match="malformed predictions") as exc_info:
        recognizer.recognize(np.zeros((64, 64, 3), dtype=np.uint8))
    assert exc_info.value.__cause__ is not None


def test_well_formed_ocr_predictions_unchanged_by_error_boundary() -> None:
    """Happy-path normalization output stays identical."""
    recognizer = TextRecognizer(
        engine_factory=lambda **_: _FakePaddleOCR(
            responses=[
                [
                    {
                        "rec_texts": [" EXIT "],
                        "rec_scores": [0.98765],
                        "rec_boxes": np.array([[1, 2, 30, 40]]),
                    }
                ]
            ]
        )
    )
    assert recognizer.recognize(np.zeros((64, 64, 3), dtype=np.uint8)) == [
        {
            "text": "EXIT",
            "confidence": 0.9877,
            "bounding_box": {"x1": 1, "y1": 2, "x2": 30, "y2": 40},
        }
    ]
