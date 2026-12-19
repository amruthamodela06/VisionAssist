"""Image validation and Phase 3 sequential analysis orchestration service."""

from __future__ import annotations

import io
import logging
import time
import uuid
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import Settings
from app.core.exceptions import (
    ContextFusionError,
    DepthEstimationError,
    EmptyFileError,
    ImageDimensionsExceededError,
    InvalidImageError,
    ObjectDetectionError,
    OCRError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    VLMError,
    VLMResponseError,
    VLMTimeoutError,
    VLMUnavailableError,
)
from app.modules.context_fusion import ContextFusion
from app.modules.depth_estimation import (
    DepthEstimationResult,
    DepthEstimator,
    associate_objects_with_depth,
)
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.services.vlm_service import VLMService
from app.schemas.response import (
    AnalysisResult,
    AnalyzeResponse,
    BoundingBox,
    ContextFusionResult,
    DepthAnalysis,
    DepthRegionSummary,
    DetectedObject,
    ImageMetadata,
    ModuleExecutionStatus,
    ModuleStatusSummary,
    RecognizedText,
    RelativeDepthEstimate,
    RelativeDepthRange,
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
        depth_estimator: DepthEstimator | None = None,
        context_fusion: ContextFusion | None = None,
        vlm_service: VLMService | None = None,
    ) -> None:
        self._settings = settings
        self._object_detector = object_detector or ObjectDetector(settings=settings)
        self._text_recognizer = text_recognizer or TextRecognizer(settings=settings)
        self._depth_estimator = depth_estimator or DepthEstimator(settings=settings)
        self._context_fusion = context_fusion or ContextFusion(settings=settings)
        if vlm_service is not None:
            self._vlm_service: VLMService | None = vlm_service
        elif settings.vlm_enabled:
            self._vlm_service = VLMService(settings=settings)
        else:
            self._vlm_service = None

    def preload_models(self) -> None:
        """Optionally warm up all AI modules once at application startup."""
        for name, loader in (
            ("object_detection", self._object_detector.load_model),
            ("ocr", self._text_recognizer.load_model),
            ("depth_estimation", self._depth_estimator.load_model),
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
        """Validate an uploaded image and sequentially run YOLO, OCR, and Depth."""
        req_id = request_id or uuid.uuid4().hex
        total_start = time.perf_counter()

        self._validate_content_type(content_type, req_id)
        self._validate_size(image_bytes, req_id)
        metadata, decoded_bgr = self._decode_and_validate_image(image_bytes, req_id)

        raw_objects, det_status, det_ms = self._run_object_detection(decoded_bgr, req_id)
        recognized_text, ocr_status, ocr_ms = self._run_ocr(decoded_bgr, req_id)
        depth_result, depth_payload, depth_status, depth_ms, depth_post_ms = (
            self._run_depth_estimation(decoded_bgr, req_id)
        )

        enriched_objects, assoc_ms = self._associate_depth(
            raw_objects=raw_objects,
            depth_result=depth_result,
            request_id=req_id,
        )
        context_payload, fusion_status, fusion_ms = self._run_context_fusion(
            objects=enriched_objects,
            recognized_text=recognized_text,
            depth=depth_payload,
            image_width=metadata.width,
            image_height=metadata.height,
            request_id=req_id,
        )
        scene_description, vlm_status, vlm_ms = self._run_vlm(
            image_bytes=image_bytes,
            context=context_payload,
            request_id=req_id,
        )

        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        statuses = (
            det_status.status,
            ocr_status.status,
            depth_status.status,
            fusion_status.status,
            vlm_status.status,
        )
        active_statuses = [s for s in statuses if s != "disabled"]
        if active_statuses and all(s == "success" for s in active_statuses):
            overall_status = "success"
            message = "Image analyzed successfully."
        elif active_statuses and all(s == "error" for s in active_statuses):
            overall_status = "error"
            message = (
                "Image analysis failed; all AI modules encountered errors."
            )
        else:
            overall_status = "partial_success"
            message = (
                "Image analyzed with partial results; one or more AI modules failed."
            )

        logger.info(
            "Image analysis completed",
            extra={
                "request_id": req_id,
                "image_format": metadata.format,
                "width": metadata.width,
                "height": metadata.height,
                "object_count": len(enriched_objects),
                "text_count": len(recognized_text),
                "object_detection_ms": det_ms,
                "ocr_ms": ocr_ms,
                "depth_estimation_ms": depth_ms,
                "depth_postprocess_ms": depth_post_ms,
                "object_depth_association_ms": assoc_ms,
                "context_fusion_ms": fusion_ms,
                "vlm_ms": vlm_ms,
                "total_analysis_ms": total_ms,
            },
        )

        return AnalyzeResponse(
            request_id=req_id,
            status=overall_status,
            message=message,
            image=metadata,
            analysis=AnalysisResult(
                objects=enriched_objects,
                recognized_text=recognized_text,
                depth=depth_payload,
                context=context_payload,
                scene_description=scene_description,
            ),
            module_status=ModuleStatusSummary(
                object_detection=det_status,
                ocr=ocr_status,
                depth_estimation=depth_status,
                context_fusion=fusion_status,
                vlm=vlm_status,
            ),
            timings_ms=TimingsMetadata(
                object_detection_ms=det_ms,
                ocr_ms=ocr_ms,
                depth_estimation_ms=depth_ms,
                depth_postprocess_ms=depth_post_ms,
                object_depth_association_ms=assoc_ms,
                context_fusion_ms=fusion_ms,
                vlm_ms=vlm_ms,
                total_analysis_ms=total_ms,
            ),
        )

    def _run_object_detection(
        self,
        image_bgr: np.ndarray,
        request_id: str,
    ) -> tuple[list[dict[str, Any]], ModuleExecutionStatus, float | None]:
        """Run YOLO11n object detection with isolated failure handling."""
        start = time.perf_counter()
        try:
            raw_detections = self._object_detector.detect(image_bgr)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return raw_detections, ModuleExecutionStatus(status="success", error=None), elapsed_ms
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

    def _run_depth_estimation(
        self,
        image_bgr: np.ndarray,
        request_id: str,
    ) -> tuple[
        DepthEstimationResult | None,
        DepthAnalysis | None,
        ModuleExecutionStatus,
        float | None,
        float | None,
    ]:
        """Run Depth Anything V2 Small with isolated failure handling."""
        start = time.perf_counter()
        try:
            result = self._depth_estimator.estimate(image_bgr)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            depth_payload = DepthAnalysis(
                status="success",
                width=result.width,
                height=result.height,
                relative_depth_range=RelativeDepthRange(
                    minimum=result.minimum,
                    maximum=result.maximum,
                ),
                summary=DepthRegionSummary(**result.summary),
            )
            return (
                result,
                depth_payload,
                ModuleExecutionStatus(status="success", error=None),
                elapsed_ms,
                result.postprocess_time_ms,
            )
        except DepthEstimationError:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "Depth estimation module failed",
                extra={"request_id": request_id, "depth_estimation_ms": elapsed_ms},
            )
            return (
                None,
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="Depth estimation module failed during processing.",
                ),
                elapsed_ms,
                None,
            )
        except Exception:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception(
                "Unexpected error in depth estimation module",
                extra={"request_id": request_id, "depth_estimation_ms": elapsed_ms},
            )
            return (
                None,
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="Depth estimation module failed during processing.",
                ),
                elapsed_ms,
                None,
            )


    def _associate_depth(
        self,
        *,
        raw_objects: list[dict[str, Any]],
        depth_result: DepthEstimationResult | None,
        request_id: str,
    ) -> tuple[list[DetectedObject], float | None]:
        """Associate relative depth with detections using isolated failure handling."""
        if not raw_objects:
            return [], 0.0 if depth_result is not None else None

        enriched_dicts = raw_objects
        assoc_ms = None

        if depth_result is not None:
            start = time.perf_counter()
            try:
                enriched_dicts = associate_objects_with_depth(
                    raw_objects,
                    depth_result.normalized_depth_map,
                    central_fraction=self._settings.depth_box_central_fraction,
                    near_threshold=self._settings.depth_near_threshold,
                    middle_threshold=self._settings.depth_middle_threshold,
                )
            except Exception:
                logger.exception(
                    "Unexpected error in object depth association",
                    extra={"request_id": request_id},
                )
                enriched_dicts = raw_objects

            assoc_ms = round((time.perf_counter() - start) * 1000.0, 2)

        detected_objects = []

        for item in enriched_dicts:
            try:
                detected = DetectedObject(
                    label=item["label"],
                    confidence=item["confidence"],
                    bounding_box=BoundingBox(**item["bounding_box"]),
                    relative_depth=None,
                )
            except Exception:
                logger.exception(
                    "Invalid object detection metadata",
                    extra={"request_id": request_id},
                )
                continue

            try:
                if enriched_dicts is not raw_objects and item.get("relative_depth") is not None:
                    detected.relative_depth = RelativeDepthEstimate(
                        **item["relative_depth"]
                    )
            except Exception:
                logger.exception(
                    "Invalid relative depth metadata",
                    extra={"request_id": request_id},
                )

            detected_objects.append(detected)

        return detected_objects, assoc_ms

    def _run_context_fusion(
        self,
        *,
        objects: list[DetectedObject],
        recognized_text: list[RecognizedText],
        depth: DepthAnalysis | None,
        image_width: int,
        image_height: int,
        request_id: str,
    ) -> tuple[ContextFusionResult | None, ModuleExecutionStatus, float | None]:
        """Run deterministic Phase 4 context fusion with isolated failure handling."""
        start = time.perf_counter()
        try:
            fused_dict = self._context_fusion.fuse(
                objects=[obj.model_dump() for obj in objects],
                recognized_text=[item.model_dump() for item in recognized_text],
                depth=depth.model_dump() if depth is not None else None,
                image_width=image_width,
                image_height=image_height,
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return (
                ContextFusionResult.model_validate(fused_dict),
                ModuleExecutionStatus(status="success", error=None),
                elapsed_ms,
            )
        except ContextFusionError:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "Context fusion module failed",
                extra={"request_id": request_id, "context_fusion_ms": elapsed_ms},
            )
            return (
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="Context fusion module failed during processing.",
                ),
                elapsed_ms,
            )
        except Exception:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception(
                "Unexpected error in context fusion module",
                extra={"request_id": request_id, "context_fusion_ms": elapsed_ms},
            )
            return (
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="Context fusion module failed during processing.",
                ),
                elapsed_ms,
            )

    def _run_vlm(
        self,
        *,
        image_bytes: bytes,
        context: ContextFusionResult | None,
        request_id: str,
    ) -> tuple[str | None, ModuleExecutionStatus, float | None]:
        """Run VLM scene description with isolated, sanitized failure handling."""
        if not self._settings.vlm_enabled or self._vlm_service is None:
            return None, ModuleExecutionStatus(status="disabled", error=None), None

        start = time.perf_counter()
        try:
            result = self._vlm_service.describe_scene(
                image_bytes=image_bytes,
                scene_context=context.model_dump() if context is not None else None,
            )
            return (
                result.description,
                ModuleExecutionStatus(status="success", error=None),
                result.elapsed_ms,
            )
        except VLMTimeoutError:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "VLM module timed out",
                extra={"request_id": request_id, "vlm_ms": elapsed_ms},
            )
            return (
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="VLM scene description request timed out.",
                ),
                elapsed_ms,
            )
        except VLMUnavailableError:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "VLM provider unavailable",
                extra={"request_id": request_id, "vlm_ms": elapsed_ms},
            )
            return (
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="VLM service is unavailable.",
                ),
                elapsed_ms,
            )
        except VLMResponseError as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "VLM returned invalid response",
                extra={
                    "request_id": request_id,
                    "vlm_ms": elapsed_ms,
                    "reason_code": exc.reason_code,
                },
            )
            return (
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="VLM service returned an invalid response.",
                ),
                elapsed_ms,
            )
        except VLMError:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "VLM module failed",
                extra={"request_id": request_id, "vlm_ms": elapsed_ms},
            )
            return (
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="VLM scene description failed during processing.",
                ),
                elapsed_ms,
            )
        except Exception:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception(
                "Unexpected error in VLM module",
                extra={"request_id": request_id, "vlm_ms": elapsed_ms},
            )
            return (
                None,
                ModuleExecutionStatus(
                    status="error",
                    error="VLM scene description failed during processing.",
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

    def _validate_dimensions(self, width: int, height: int, request_id: str) -> None:
        """Reject images with invalid or excessive dimensions before decoding pixels."""
        if width <= 0 or height <= 0:
            raise InvalidImageError(request_id=request_id)
        if (
            width > self._settings.max_image_width
            or height > self._settings.max_image_height
            or (width * height) > self._settings.max_image_pixels
        ):
            raise ImageDimensionsExceededError(
                max_width=self._settings.max_image_width,
                max_height=self._settings.max_image_height,
                max_pixels=self._settings.max_image_pixels,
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
                detected_format = (img.format or "").upper()
                width, height = img.size
                if detected_format not in self._settings.allowed_image_formats:
                    raise UnsupportedMediaTypeError(
                        message=(
                            f"Unsupported decoded image format '{detected_format or 'unknown'}'. "
                            "Allowed formats: JPEG, PNG, WEBP."
                        ),
                        request_id=request_id,
                    )
                self._validate_dimensions(width, height, request_id)
                img.verify()
        except (UnsupportedMediaTypeError, ImageDimensionsExceededError, InvalidImageError):
            raise
        except Image.DecompressionBombError as exc:
            raise ImageDimensionsExceededError(
                max_width=self._settings.max_image_width,
                max_height=self._settings.max_image_height,
                max_pixels=self._settings.max_image_pixels,
                request_id=request_id,
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError(request_id=request_id) from exc

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()
                detected_format = (img.format or "").upper()
                width, height = img.size
        except Image.DecompressionBombError as exc:
            raise ImageDimensionsExceededError(
                max_width=self._settings.max_image_width,
                max_height=self._settings.max_image_height,
                max_pixels=self._settings.max_image_pixels,
                request_id=request_id,
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError(request_id=request_id) from exc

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
