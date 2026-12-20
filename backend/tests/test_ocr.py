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


def _recognizer_for(
    texts: list[str], scores: list[float], **kwargs: Any
) -> TextRecognizer:
    boxes = np.array([[10, 10 + 40 * i, 120, 40 + 40 * i] for i in range(len(texts))])
    fake_engine = _FakePaddleOCR(
        responses=[[{"rec_texts": texts, "rec_scores": scores, "rec_boxes": boxes}]]
    )
    return TextRecognizer(engine_factory=lambda **_: fake_engine, **kwargs)


def test_ocr_drops_low_confidence_text_by_default() -> None:
    """Default threshold (0.5) drops low-confidence fragments typical of blur (#93)."""
    recognizer = _recognizer_for(
        ["EXIT", "Rn1ll", "PUSH", "olc"], [0.96, 0.31, 0.5, 0.4999]
    )

    result = recognizer.recognize(np.zeros((300, 300, 3), dtype=np.uint8))

    # Exactly 0.5 is kept: the threshold is inclusive.
    assert [item["text"] for item in result] == ["EXIT", "PUSH"]


def test_ocr_min_confidence_zero_keeps_every_fragment() -> None:
    """Operators can opt back in to unfiltered OCR with OCR_MIN_CONFIDENCE=0.0."""
    recognizer = _recognizer_for(["EXIT", "Rn1ll"], [0.96, 0.05], min_confidence=0.0)

    result = recognizer.recognize(np.zeros((300, 300, 3), dtype=np.uint8))

    assert [item["text"] for item in result] == ["EXIT", "Rn1ll"]


def test_ocr_drops_symbol_only_text_regardless_of_confidence() -> None:
    """Strings with no letter or digit are noise and are never shown or spoken."""
    recognizer = _recognizer_for(
        ["|", "--", " :: ", "2", "Café", "№ 5", "50%"],
        [0.99, 0.95, 0.9, 0.9, 0.9, 0.9, 0.9],
        min_confidence=0.0,
    )

    result = recognizer.recognize(np.zeros((400, 300, 3), dtype=np.uint8))

    assert [item["text"] for item in result] == ["2", "Café", "№ 5", "50%"]


def test_ocr_min_confidence_defaults_and_env_override(monkeypatch) -> None:
    """The 0.5 default applies to direct and environment-built settings alike."""
    monkeypatch.delenv("OCR_MIN_CONFIDENCE", raising=False)
    assert Settings().ocr_min_confidence == 0.5
    assert Settings.from_env().ocr_min_confidence == 0.5

    monkeypatch.setenv("OCR_MIN_CONFIDENCE", "0.0")
    assert Settings.from_env().ocr_min_confidence == 0.0

    monkeypatch.setenv("OCR_MIN_CONFIDENCE", "1.5")
    with pytest.raises(ValueError):
        Settings.from_env()
