"""PaddleOCR CPU-only text recognition module (PaddleOCR 3.x API)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from app.core.config import Settings
from app.core.exceptions import OCRError

logger = logging.getLogger("visionassist.ocr")


def _default_ocr_factory(
    *,
    lang: str,
    device: str,
    enable_mkldnn: bool,
    use_doc_orientation_classify: bool,
    use_doc_unwarping: bool,
    use_textline_orientation: bool,
) -> Any:
    """Import PaddleOCR lazily and instantiate a CPU-configured OCR pipeline."""
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang=lang,
        device=device,
        enable_mkldnn=enable_mkldnn,
        use_doc_orientation_classify=use_doc_orientation_classify,
        use_doc_unwarping=use_doc_unwarping,
        use_textline_orientation=use_textline_orientation,
    )


def _clamp_int(value: float, minimum: int, maximum: int) -> int:
    """Round and clamp a floating-point coordinate to integer image bounds."""
    return max(minimum, min(int(round(value)), maximum))


def _is_readable(text: str) -> bool:
    """Return whether OCR text has a letter or digit worth showing or speaking.

    Strings made only of punctuation or symbols (``"|"``, ``"--"``, ``"::"``)
    are typical OCR noise from edges and textures, whatever their score.
    """
    return any(ch.isalnum() for ch in text)


def _box_from_poly(poly: Any) -> tuple[float, float, float, float] | None:
    """Convert a polygon (Nx2 points) to an axis-aligned (x1, y1, x2, y2) tuple."""
    arr = np.asarray(poly, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return None
    x1 = float(np.min(arr[:, 0]))
    y1 = float(np.min(arr[:, 1]))
    x2 = float(np.max(arr[:, 0]))
    y2 = float(np.max(arr[:, 1]))
    return (x1, y1, x2, y2)


class TextRecognizer:
    """CPU-only PaddleOCR text recognizer with reusable lazy-loaded engine state."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        language: str | None = None,
        device: str | None = None,
        enable_mkldnn: bool | None = None,
        min_confidence: float | None = None,
        engine_factory: Callable[..., Any] | None = None,
    ) -> None:
        active_settings = settings or Settings()
        self._language = (
            language if language is not None else active_settings.ocr_language
        ).strip()
        resolved_device = (
            device if device is not None else active_settings.ocr_device
        ).strip().lower()
        if resolved_device != "cpu":
            raise ValueError(
                f"Unsupported OCR device '{resolved_device}'. Only 'cpu' is allowed."
            )
        self._device = resolved_device
        self._enable_mkldnn = (
            enable_mkldnn
            if enable_mkldnn is not None
            else active_settings.ocr_enable_mkldnn
        )
        self._use_doc_orientation_classify = active_settings.ocr_use_doc_orientation_classify
        self._use_doc_unwarping = active_settings.ocr_use_doc_unwarping
        self._use_textline_orientation = active_settings.ocr_use_textline_orientation
        self._min_confidence = (
            min_confidence
            if min_confidence is not None
            else active_settings.ocr_min_confidence
        )
        self._engine_factory = engine_factory or _default_ocr_factory

        self._engine: Any = None
        self._load_lock = threading.Lock()
        self._init_time_ms: float | None = None
        self._last_inference_time_ms: float | None = None

    @property
    def language(self) -> str:
        """Return configured OCR language code."""
        return self._language

    @property
    def device(self) -> str:
        """Return configured inference device ('cpu')."""
        return self._device

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying PaddleOCR engine is initialized."""
        return self._engine is not None

    @property
    def init_time_ms(self) -> float | None:
        """Return engine initialization duration in milliseconds, if loaded."""
        return self._init_time_ms

    @property
    def last_inference_time_ms(self) -> float | None:
        """Return the most recent inference duration in milliseconds."""
        return self._last_inference_time_ms

    def load_model(self) -> None:
        """Initialize and cache the PaddleOCR engine once for reuse across requests."""
        if self._engine is not None:
            return

        with self._load_lock:
            if self._engine is not None:
                return

            start = time.perf_counter()
            try:
                engine = self._engine_factory(
                    lang=self._language,
                    device=self._device,
                    enable_mkldnn=self._enable_mkldnn,
                    use_doc_orientation_classify=self._use_doc_orientation_classify,
                    use_doc_unwarping=self._use_doc_unwarping,
                    use_textline_orientation=self._use_textline_orientation,
                )
                if engine is None:
                    raise RuntimeError("OCR engine factory returned None.")
                self._engine = engine
            except Exception as exc:
                logger.exception("Failed to initialize PaddleOCR engine")
                raise OCRError("Failed to initialize OCR engine.") from exc

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self._init_time_ms = elapsed_ms
            logger.info(
                "PaddleOCR engine initialized",
                extra={"init_time_ms": elapsed_ms, "device": self._device},
            )

    def recognize(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Extract visible text regions from an image array using CPU inference.

        Args:
            image: Decoded image array in HxWxC (BGR) format.

        Returns:
            List of normalized OCR dicts with ``text``, ``confidence``, and
            ``bounding_box`` (``x1``, ``y1``, ``x2``, ``y2`` in pixels).
        """
        if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            raise OCRError("Invalid image array provided for OCR.")

        self.load_model()

        height, width = image.shape[:2]
        start = time.perf_counter()
        try:
            results = self._engine.predict(image)
        except Exception as exc:
            logger.exception("PaddleOCR inference failed")
            raise OCRError("OCR inference failed.") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self._last_inference_time_ms = elapsed_ms

        recognized = self._normalize_results(results, width=width, height=height)
        logger.info(
            "PaddleOCR inference completed",
            extra={
                "inference_time_ms": elapsed_ms,
                "text_count": len(recognized),
                "device": self._device,
            },
        )
        return recognized

    def _normalize_results(
        self,
        results: Any,
        *,
        width: int,
        height: int,
    ) -> list[dict[str, Any]]:
        """Convert PaddleOCR 3.x prediction output into normalized API dictionaries."""
        if not results:
            return []

        first_result = results[0]
        if first_result is None:
            return []

        if isinstance(first_result, dict) or hasattr(first_result, "get"):
            rec_texts = first_result.get("rec_texts") or []
            rec_scores = first_result.get("rec_scores") or []
            rec_boxes = first_result.get("rec_boxes")
            rec_polys = first_result.get("rec_polys")
        else:
            rec_texts = getattr(first_result, "rec_texts", None) or []
            rec_scores = getattr(first_result, "rec_scores", None) or []
            rec_boxes = getattr(first_result, "rec_boxes", None)
            rec_polys = getattr(first_result, "rec_polys", None)

        if len(rec_texts) == 0:
            return []

        boxes_list: list[Any] = []
        if rec_boxes is not None and len(rec_boxes) > 0:
            boxes_list = (
                rec_boxes.tolist() if hasattr(rec_boxes, "tolist") else list(rec_boxes)
            )
        elif rec_polys is not None and len(rec_polys) > 0:
            boxes_list = [
                _box_from_poly(poly) for poly in rec_polys
            ]

        normalized_items: list[dict[str, Any]] = []
        for idx, text in enumerate(rec_texts):
            cleaned_text = str(text).strip()
            if not _is_readable(cleaned_text):
                continue

            score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
            if score < self._min_confidence:
                continue

            raw_box = boxes_list[idx] if idx < len(boxes_list) else None
            if raw_box is None or len(raw_box) < 4:
                continue

            x1 = _clamp_int(float(raw_box[0]), 0, width)
            y1 = _clamp_int(float(raw_box[1]), 0, height)
            x2 = _clamp_int(float(raw_box[2]), 0, width)
            y2 = _clamp_int(float(raw_box[3]), 0, height)
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1

            normalized_items.append(
                {
                    "text": cleaned_text,
                    "confidence": round(score, 4),
                    "bounding_box": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    },
                }
            )
        return normalized_items
