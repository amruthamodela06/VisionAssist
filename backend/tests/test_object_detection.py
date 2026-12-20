"""Unit tests for the YOLO11n object detection module (no network/weights required)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from app.core.config import Settings
from app.core.exceptions import ObjectDetectionError
from app.modules.object_detection import ObjectDetector


@dataclass
class _FakeBoxes:
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    def __len__(self) -> int:
        return len(self.xyxy)


@dataclass
class _FakeResult:
    boxes: _FakeBoxes | None
    names: dict[int, str]


class _FakeYOLO:
    def __init__(self, responses: list[list[_FakeResult]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = responses or []
        self._call_index = 0

    def predict(
        self,
        source: np.ndarray,
        conf: float,
        device: str,
        verbose: bool = False,
    ) -> list[_FakeResult]:
        self.calls.append(
            {
                "shape": source.shape,
                "conf": conf,
                "device": device,
                "verbose": verbose,
            }
        )
        if not self._responses:
            return []
        idx = min(self._call_index, len(self._responses) - 1)
        self._call_index += 1
        return self._responses[idx]


def test_yolo_model_initializes_once_and_reuses_instance() -> None:
    """Verify load_model initializes the underlying model only once across calls."""
    factory_calls: list[str] = []
    fake_model = _FakeYOLO(
        responses=[
            [
                _FakeResult(
                    boxes=_FakeBoxes(
                        xyxy=np.array([[10.0, 20.0, 100.0, 200.0]]),
                        conf=np.array([0.91]),
                        cls=np.array([0]),
                    ),
                    names={0: "person"},
                )
            ]
        ]
    )

    def _factory(path: str) -> _FakeYOLO:
        factory_calls.append(path)
        return fake_model

    detector = ObjectDetector(model_path="yolo11n.pt", model_factory=_factory)
    assert detector.is_loaded is False

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    detector.detect(img)
    detector.detect(img)

    assert detector.is_loaded is True
    assert detector.init_time_ms is not None and detector.init_time_ms >= 0.0
    assert detector.last_inference_time_ms is not None
    assert len(factory_calls) == 1
    assert len(fake_model.calls) == 2


def test_yolo_successful_single_and_multiple_object_detection() -> None:
    """Verify single and multiple objects are returned with labels, confidences, and boxes."""
    fake_model = _FakeYOLO(
        responses=[
            [
                _FakeResult(
                    boxes=_FakeBoxes(
                        xyxy=np.array(
                            [
                                [10.4, 20.6, 150.2, 220.8],
                                [200.1, 30.0, 300.9, 180.4],
                            ]
                        ),
                        conf=np.array([0.94123, 0.78546]),
                        cls=np.array([0, 56]),
                    ),
                    names={0: "person", 56: "chair"},
                )
            ]
        ]
    )
    detector = ObjectDetector(model_factory=lambda _: fake_model)
    img = np.zeros((300, 400, 3), dtype=np.uint8)

    detections = detector.detect(img)

    assert detections == [
        {
            "label": "person",
            "confidence": 0.9412,
            "bounding_box": {"x1": 10, "y1": 21, "x2": 150, "y2": 221},
        },
        {
            "label": "chair",
            "confidence": 0.7855,
            "bounding_box": {"x1": 200, "y1": 30, "x2": 301, "y2": 180},
        },
    ]


def test_yolo_empty_detection_returns_empty_list() -> None:
    """Verify images with no detections return an empty list."""
    fake_model = _FakeYOLO(
        responses=[
            [
                _FakeResult(
                    boxes=_FakeBoxes(
                        xyxy=np.empty((0, 4)),
                        conf=np.empty((0,)),
                        cls=np.empty((0,)),
                    ),
                    names={0: "person"},
                )
            ]
        ]
    )
    detector = ObjectDetector(model_factory=lambda _: fake_model)
    img = np.zeros((200, 200, 3), dtype=np.uint8)

    assert detector.detect(img) == []


def test_yolo_bounding_box_clamped_to_image_dimensions() -> None:
    """Verify bounding-box coordinates are clamped to [0, width] and [0, height]."""
    fake_model = _FakeYOLO(
        responses=[
            [
                _FakeResult(
                    boxes=_FakeBoxes(
                        xyxy=np.array([[-12.3, -5.8, 350.7, 290.9]]),
                        conf=np.array([0.88]),
                        cls=np.array([2]),
                    ),
                    names={2: "car"},
                )
            ]
        ]
    )
    detector = ObjectDetector(model_factory=lambda _: fake_model)
    img = np.zeros((240, 320, 3), dtype=np.uint8)

    detections = detector.detect(img)
    assert detections == [
        {
            "label": "car",
            "confidence": 0.88,
            "bounding_box": {"x1": 0, "y1": 0, "x2": 320, "y2": 240},
        }
    ]


def test_yolo_cpu_configuration_enforced_and_passed_to_predict() -> None:
    """Verify CPU device and confidence threshold are passed to model.predict."""
    fake_model = _FakeYOLO(responses=[[]])
    settings = Settings(yolo_confidence_threshold=0.35, yolo_device="cpu")
    detector = ObjectDetector(settings=settings, model_factory=lambda _: fake_model)
    img = np.zeros((100, 120, 3), dtype=np.uint8)

    detector.detect(img)

    assert detector.device == "cpu"
    assert fake_model.calls[0]["device"] == "cpu"
    assert fake_model.calls[0]["conf"] == 0.35

    with pytest.raises(ValueError):
        ObjectDetector(device="cuda", model_factory=lambda _: fake_model)


def test_yolo_model_initialization_failure_raises_domain_error() -> None:
    """Verify model load failures raise ObjectDetectionError."""

    def _failing_factory(_: str) -> Any:
        raise OSError("Missing weights file")

    detector = ObjectDetector(model_factory=_failing_factory)
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ObjectDetectionError, match="Failed to initialize"):
        detector.detect(img)
    assert detector.is_loaded is False


def test_yolo_inference_failure_raises_domain_error() -> None:
    """Verify inference runtime failures raise ObjectDetectionError."""

    class _CrashingYOLO:
        def predict(self, **kwargs: Any) -> Any:
            raise RuntimeError("Unexpected tensor mismatch")

    detector = ObjectDetector(model_factory=lambda _: _CrashingYOLO())
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ObjectDetectionError, match="inference failed"):
        detector.detect(img)


def test_yolo_invalid_image_input_raises_domain_error() -> None:
    """Verify empty or invalid numpy array is rejected before inference."""
    detector = ObjectDetector(model_factory=lambda _: _FakeYOLO())
    with pytest.raises(ObjectDetectionError, match="Invalid image"):
        detector.detect(np.array([]))


# --- BUG-020 (#81): malformed predictions map to ObjectDetectionError ----------


@pytest.mark.parametrize(
    "bad_result",
    [
        # Non-numeric coordinate -> float() ValueError
        _FakeResult(
            boxes=_FakeBoxes(
                xyxy=np.array([["a", "b", "c", "d"]], dtype=object),
                conf=np.array([0.9]),
                cls=np.array([0]),
            ),
            names={0: "person"},
        ),
        # None class id -> int() TypeError
        _FakeResult(
            boxes=_FakeBoxes(
                xyxy=np.array([[1.0, 2.0, 3.0, 4.0]]),
                conf=np.array([0.9]),
                cls=np.array([None], dtype=object),
            ),
            names={0: "person"},
        ),
        # Boxes object missing xyxy/conf/cls -> AttributeError
        _FakeResult(boxes=object(), names={0: "person"}),  # type: ignore[arg-type]
    ],
    ids=["non_numeric_coords", "none_class_id", "boxes_missing_attributes"],
)
def test_malformed_yolo_predictions_raise_domain_error(bad_result: _FakeResult) -> None:
    """Malformed model output must surface as ObjectDetectionError, not raw errors."""

    class _Model:
        def predict(self, **_: Any) -> list[_FakeResult]:
            return [bad_result]

    detector = ObjectDetector(model_factory=lambda _path: _Model())
    with pytest.raises(ObjectDetectionError, match="malformed predictions") as exc_info:
        detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))
    assert not isinstance(exc_info.value, (ValueError, TypeError, AttributeError))
    assert exc_info.value.__cause__ is not None


def test_well_formed_yolo_predictions_unchanged_by_error_boundary() -> None:
    """Happy-path normalization output stays identical."""
    model = _FakeYOLO(
        responses=[
            [
                _FakeResult(
                    boxes=_FakeBoxes(
                        xyxy=np.array([[10.4, 20.6, 100.0, 200.0]]),
                        conf=np.array([0.91234]),
                        cls=np.array([0]),
                    ),
                    names={0: "person"},
                )
            ]
        ]
    )
    detector = ObjectDetector(model_factory=lambda _path: model)
    assert detector.detect(np.zeros((240, 320, 3), dtype=np.uint8)) == [
        {
            "label": "person",
            "confidence": 0.9123,
            "bounding_box": {"x1": 10, "y1": 21, "x2": 100, "y2": 200},
        }
    ]
