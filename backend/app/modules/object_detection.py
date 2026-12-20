"""YOLO11n CPU-only object detection module."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from app.core.config import Settings
from app.core.exceptions import ObjectDetectionError

logger = logging.getLogger("visionassist.object_detection")


def _default_model_factory(model_path: str) -> Any:
    """Import Ultralytics lazily and instantiate a YOLO model."""
    if "YOLO_CONFIG_DIR" not in os.environ:
        os.environ["YOLO_CONFIG_DIR"] = os.path.join(
            tempfile.gettempdir(), "visionassist_ultralytics"
        )
    from ultralytics import YOLO

    return YOLO(model_path)


def _clamp_int(value: float, minimum: int, maximum: int) -> int:
    """Round and clamp a floating-point coordinate to integer image bounds."""
    return max(minimum, min(int(round(value)), maximum))


def _resolve_label(names: Any, class_id: int) -> str:
    """Map a numeric YOLO class ID to its human-readable class label."""
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


class ObjectDetector:
    """CPU-only YOLO11n object detector with reusable lazy-loaded model state."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model_path: str | None = None,
        confidence_threshold: float | None = None,
        device: str | None = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        active_settings = settings or Settings()
        self._model_path = (
            model_path
            if model_path is not None
            else active_settings.resolve_yolo_model_path()
        )
        self._confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else active_settings.yolo_confidence_threshold
        )
        resolved_device = (
            device if device is not None else active_settings.yolo_device
        ).strip().lower()
        if resolved_device != "cpu":
            raise ValueError(
                f"Unsupported YOLO device '{resolved_device}'. Only 'cpu' is allowed."
            )
        self._device = resolved_device
        self._model_factory = model_factory or _default_model_factory

        self._model: Any = None
        self._load_lock = threading.Lock()
        self._init_time_ms: float | None = None
        self._last_inference_time_ms: float | None = None

    @property
    def device(self) -> str:
        """Return configured inference device ('cpu')."""
        return self._device

    @property
    def confidence_threshold(self) -> float:
        """Return configured detection confidence threshold."""
        return self._confidence_threshold

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying YOLO model is loaded."""
        return self._model is not None

    @property
    def init_time_ms(self) -> float | None:
        """Return model initialization duration in milliseconds, if loaded."""
        return self._init_time_ms

    @property
    def last_inference_time_ms(self) -> float | None:
        """Return the most recent inference duration in milliseconds."""
        return self._last_inference_time_ms

    def load_model(self) -> None:
        """Load and cache the YOLO model once for reuse across requests."""
        if self._model is not None:
            return

        with self._load_lock:
            if self._model is not None:
                return

            start = time.perf_counter()
            try:
                model = self._model_factory(self._model_path)
                if model is None:
                    raise RuntimeError("Model factory returned None.")
                self._model = model
            except Exception as exc:
                logger.exception("Failed to initialize YOLO object detection model")
                raise ObjectDetectionError(
                    "Failed to initialize object detection model."
                ) from exc

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self._init_time_ms = elapsed_ms
            logger.info(
                "YOLO object detection model initialized",
                extra={"init_time_ms": elapsed_ms, "device": self._device},
            )

    def detect(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Detect objects in an image array using CPU inference.

        Args:
            image: Decoded image array in HxWxC (BGR/RGB) format.

        Returns:
            List of normalized detection dicts with ``label``, ``confidence``,
            and ``bounding_box`` (``x1``, ``y1``, ``x2``, ``y2`` in pixels).
        """
        if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            raise ObjectDetectionError("Invalid image array provided for object detection.")

        self.load_model()

        height, width = image.shape[:2]
        start = time.perf_counter()
        try:
            results = self._model.predict(
                source=image,
                conf=self._confidence_threshold,
                device=self._device,
                verbose=False,
            )
        except Exception as exc:
            logger.exception("YOLO inference failed")
            raise ObjectDetectionError("Object detection inference failed.") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self._last_inference_time_ms = elapsed_ms

        try:
            detections = self._normalize_results(results, width=width, height=height)
        except ObjectDetectionError:
            raise
        except Exception as exc:
            logger.exception("YOLO result normalization failed")
            raise ObjectDetectionError(
                "Object detection produced malformed predictions."
            ) from exc
        logger.info(
            "YOLO inference completed",
            extra={
                "inference_time_ms": elapsed_ms,
                "detection_count": len(detections),
                "device": self._device,
            },
        )
        return detections

    def _normalize_results(
        self,
        results: Any,
        *,
        width: int,
        height: int,
    ) -> list[dict[str, Any]]:
        """Convert Ultralytics prediction output into normalized API dictionaries."""
        if not results:
            return []

        first_result = results[0]
        boxes = getattr(first_result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(first_result, "names", {}) or getattr(self._model, "names", {})
        xyxy_list = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else list(boxes.xyxy)
        conf_list = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else list(boxes.conf)
        cls_list = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else list(boxes.cls)

        detections: list[dict[str, Any]] = []
        for coords, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            if len(coords) < 4:
                continue
            x1 = _clamp_int(float(coords[0]), 0, width)
            y1 = _clamp_int(float(coords[1]), 0, height)
            x2 = _clamp_int(float(coords[2]), 0, width)
            y2 = _clamp_int(float(coords[3]), 0, height)
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1

            detections.append(
                {
                    "label": _resolve_label(names, int(cls_id)),
                    "confidence": round(float(conf), 4),
                    "bounding_box": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    },
                }
            )
        return detections
