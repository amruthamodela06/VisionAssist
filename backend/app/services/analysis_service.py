"""Image validation and Phase 1 analysis orchestration service."""

from __future__ import annotations

import io
import logging
import uuid

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import Settings
from app.core.exceptions import (
    EmptyFileError,
    InvalidImageError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.schemas.response import AnalysisResult, AnalyzeResponse, ImageMetadata

logger = logging.getLogger("visionassist.service")


class AnalysisService:
    """Orchestrates image validation and the scene-analysis pipeline."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def analyze_image(
        self,
        image_bytes: bytes,
        content_type: str | None,
        request_id: str | None = None,
    ) -> AnalyzeResponse:
        """Validate an uploaded image and return Phase 1 metadata and placeholder analysis."""
        req_id = request_id or uuid.uuid4().hex

        self._validate_content_type(content_type, req_id)
        self._validate_size(image_bytes, req_id)
        metadata = self._decode_and_validate_image(image_bytes, req_id)

        logger.info(
            "Image validated successfully",
            extra={
                "request_id": req_id,
                "image_format": metadata.format,
                "width": metadata.width,
                "height": metadata.height,
            },
        )

        return AnalyzeResponse(
            request_id=req_id,
            status="success",
            message=(
                "Image received successfully. "
                "AI processing will be added in subsequent phases."
            ),
            image=metadata,
            analysis=AnalysisResult(
                objects=[],
                recognized_text=[],
                depth=None,
                scene_description=None,
            ),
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
    ) -> ImageMetadata:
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

        return ImageMetadata(
            format=detected_format,
            width=width,
            height=height,
        )
