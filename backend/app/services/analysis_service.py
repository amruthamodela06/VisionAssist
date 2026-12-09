"""Image validation and Phase 2 sequential analysis orchestration service."""

from __future__ import annotations

import io
import logging
import time
import uuid

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import Settings
from app.core.exceptions import (
    EmptyFileError,
    InvalidImageError,
    ObjectDetectionError,
    OCRError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.schemas.response import (
    AnalysisResult,
    AnalyzeResponse,
    BoundingBox,
    DetectedObject,
    ImageMetadata,
    ModuleExecutionStatus,
    ModuleStatusSummary,
    RecognizedText,
    TimingsMetadata,
)

logger = logging.getLogger("visionassist.service")


class AnalysisService:
    """Orchestrates image validation and sequential CPU vision modules."""

    def __init__(
        self,
        settings: Settings,
        object_detector: ObjectDetector | None = None,
        text_recognizer: TextRecognizer | None = None,
    ) -> None:
        self._settings = settings
        self._object_detector = object_detector or ObjectDetector(settings=settings)
        self._text_recognizer = text_recognizer or TextRecognizer(settings=settings)

    def preload_models(self) -> None:
        """Optionally warm up both AI modules once at application startup."""
        for name, loader in (
            ("object_detection", self._object_detector.load_model),
            ("ocr", self._text_recognizer.load_model),
        ):
            try:
                loader()
            except Exception:
                logger.exception("Eager preload failed for module '%s'", name)

    def analyze_image(
        self,
        image_bytes: bytes,
        content_type: str | None,
        request_id: str | None = None,
    ) -> AnalyzeResponse:
        """Validate an uploaded image and sequentially run YOLO11n and PaddleOCR."""
        req_id = request_id or uuid.uuid4().hex
        total_start = time.perf_counter()

        self._validate_content_type(content_type, req_id)
        self._validate_size(image_bytes, req_id)
        metadata, decoded_bgr = self._decode_and_validate_image(image_bytes, req_id)

        detected_objects, det_status, det_ms = self._run_object_detection(
            decoded_bgr, req_id
        )
        recognized_text, ocr_status, ocr_ms = self._run_ocr(decoded_bgr, req_id)

        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        if det_status.status == "success" and ocr_status.status == "success":
            overall_status = "success"
            message = "Image analyzed successfully."
        elif det_status.status == "error" and ocr_status.status == "error":
            overall_status = "error"
            message = (
                "Image analysis failed; both object detection and OCR modules encountered errors."
            )
        else:
            overall_status = "partial_success"
            message = "Image analyzed with partial results; one AI module failed."

        logger.info(
            "Image analysis completed",
            extra={
                "request_id": req_id,
                "image_format": metadata.format,
                "width": metadata.width,
                "height": metadata.height,
                "object_count": len(detected_objects),
                "text_count": len(recognized_text),
                "object_detection_ms": det_ms,
                "ocr_ms": ocr_ms,
                "total_analysis_ms": total_ms,
            },
        )

        return AnalyzeResponse(
            request_id=req_id,
            status=overall_status,
            message=message,
            image=metadata,
            analysis=AnalysisResult(
                objects=detected_objects,
                recognized_text=recognized_text,
                depth=None,
                scene_description=None,
            ),
            module_status=ModuleStatusSummary(
                object_detection=det_status,
                ocr=ocr_status,
            ),
            timings_ms=TimingsMetadata(
                object_detection_ms=det_ms,
                ocr_ms=ocr_ms,
                total_analysis_ms=total_ms,
            ),
        )

    def _run_object_detection(
        self,
        image_bgr: np.ndarray,
        request_id: str,
    ) -> tuple[list[DetectedObject], ModuleExecutionStatus, float | None]:
        """Run YOLO11n object detection with isolated failure handling."""
        start = time.perf_counter()
        try:
            raw_detections = self._object_detector.detect(image_bgr)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            objects = [
                DetectedObject(
                    label=item["label"],
                    confidence=item["confidence"],
                    bounding_box=BoundingBox(**item["bounding_box"]),
                )
                for item in raw_detections
            ]
            return objects, ModuleExecutionStatus(status="success", error=None), elapsed_ms
        except ObjectDetectionError:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "Object detection module failed",
                extra={"request_id": request_id, "object_detection_ms": elapsed_ms},
            )
            return (
                [],
                ModuleExecutionStatus(
                    status="error",
                    error="Object detection module failed during processing.",
                ),
                elapsed_ms,
            )
        except Exception:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception(
                "Unexpected error in object detection module",
                extra={"request_id": request_id, "object_detection_ms": elapsed_ms},
            )
            return (
                [],
                ModuleExecutionStatus(
                    status="error",
                    error="Object detection module failed during processing.",
                ),
                elapsed_ms,
            )

    def _run_ocr(
        self,
        image_bgr: np.ndarray,
        request_id: str,
    ) -> tuple[list[RecognizedText], ModuleExecutionStatus, float | None]:
        """Run PaddleOCR with isolated failure handling."""
        start = time.perf_counter()
        try:
            raw_texts = self._text_recognizer.recognize(image_bgr)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            recognized = [
                RecognizedText(
                    text=item["text"],
                    confidence=item["confidence"],
                    bounding_box=BoundingBox(**item["bounding_box"]),
                )
                for item in raw_texts
            ]
            return recognized, ModuleExecutionStatus(status="success", error=None), elapsed_ms
        except OCRError:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "OCR module failed",
                extra={"request_id": request_id, "ocr_ms": elapsed_ms},
            )
            return (
                [],
                ModuleExecutionStatus(
                    status="error",
                    error="OCR module failed during processing.",
                ),
                elapsed_ms,
            )
        except Exception:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception(
                "Unexpected error in OCR module",
                extra={"request_id": request_id, "ocr_ms": elapsed_ms},
            )
            return (
                [],
                ModuleExecutionStatus(
                    status="error",
                    error="OCR module failed during processing.",
                ),
                elapsed_ms,
            )

    def _validate_content_type(self, content_type: str | None, request_id: str) -> None:
        """Ensure the declared HTTP content type is an allowed image type."""
        normalized = (content_type or "").split(";")[0].strip().lower()
        if normalized not in self._settings.allowed_content_types:
            raise UnsupportedMediaTypeError(
                message=(
                    "Unsupported content type. "
                    "Allowed types: image/jpeg, image/jpg, image/png, image/webp."
                ),
                request_id=request_id,
            )

    def _validate_size(self, image_bytes: bytes, request_id: str) -> None:
        """Ensure the uploaded payload is non-empty and within the size limit."""
        if not image_bytes:
            raise EmptyFileError(request_id=request_id)
        if len(image_bytes) > self._settings.max_upload_size_bytes:
            raise PayloadTooLargeError(
                max_size_mb=self._settings.max_upload_size_mb,
                request_id=request_id,
            )

    def _decode_and_validate_image(
        self,
        image_bytes: bytes,
        request_id: str,
    ) -> tuple[ImageMetadata, np.ndarray]:
        """Decode image bytes with Pillow and OpenCV to confirm format and integrity."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError(request_id=request_id) from exc

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()
                detected_format = (img.format or "").upper()
                width, height = img.size
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError(request_id=request_id) from exc

        if detected_format not in self._settings.allowed_image_formats:
            raise UnsupportedMediaTypeError(
                message=(
                    f"Unsupported decoded image format '{detected_format or 'unknown'}'. "
                    "Allowed formats: JPEG, PNG, WEBP."
                ),
                request_id=request_id,
            )

        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        decoded_cv = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if decoded_cv is None or decoded_cv.size == 0 or width <= 0 or height <= 0:
            raise InvalidImageError(request_id=request_id)

        return (
            ImageMetadata(
                format=detected_format,
                width=width,
                height=height,
            ),
            decoded_cv,
        )
