"""Custom domain exceptions and FastAPI exception handlers."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("visionassist.exceptions")


class VisionAssistError(Exception):
    """Base exception for handled application errors."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "bad_request",
        request_id: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.request_id = request_id
        self.headers = headers


class EmptyFileError(VisionAssistError):
    """Raised when an uploaded file has zero bytes."""

    def __init__(self, request_id: str | None = None) -> None:
        super().__init__(
            message="Uploaded image file is empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="empty_file",
            request_id=request_id,
        )


class UnsupportedMediaTypeError(VisionAssistError):
    """Raised when the declared or decoded file format is not supported."""

    def __init__(
        self,
        message: str = "Unsupported image format. Allowed formats: JPEG, JPG, PNG, WebP.",
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            error_code="unsupported_media_type",
            request_id=request_id,
        )


class PayloadTooLargeError(VisionAssistError):
    """Raised when the uploaded image exceeds the configured size limit."""

    def __init__(self, max_size_mb: int, request_id: str | None = None) -> None:
        super().__init__(
            message=f"Uploaded image exceeds the maximum allowed size of {max_size_mb} MB.",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="payload_too_large",
            request_id=request_id,
        )


class InvalidImageError(VisionAssistError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""

    def __init__(
        self,
        message: str = "Uploaded file is corrupted or not a valid image.",
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_image",
            request_id=request_id,
        )


class ImageDimensionsExceededError(VisionAssistError):
    """Raised when decoded image dimensions or total pixels exceed configured limits."""

    def __init__(
        self,
        max_width: int,
        max_height: int,
        max_pixels: int,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message=(
                f"Uploaded image exceeds maximum allowed dimensions ({max_width}x{max_height}) "
                f"or pixel limit ({max_pixels} pixels)."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="image_dimensions_exceeded",
            request_id=request_id,
        )


class ServiceBusyError(VisionAssistError):
    """Raised when process-local analysis concurrency capacity is exhausted."""

    def __init__(
        self,
        request_id: str | None = None,
        retry_after_seconds: int = 5,
    ) -> None:
        retry_after = max(1, int(retry_after_seconds))
        super().__init__(
            message="Analysis service is currently busy. Please retry shortly.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="service_busy",
            request_id=request_id,
            headers={"Retry-After": str(retry_after)},
        )


class UnauthorizedError(VisionAssistError):
    """Raised when authentication credentials are missing, malformed, invalid, or expired."""

    def __init__(
        self,
        message: str = "Authentication credentials are missing or invalid.",
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="unauthorized",
            request_id=request_id,
            headers={"WWW-Authenticate": "Bearer"},
        )


class RateLimitExceededError(VisionAssistError):
    """Raised when an authentication endpoint exceeds its allowed request budget."""

    def __init__(
        self,
        request_id: str | None = None,
        retry_after_seconds: int = 60,
    ) -> None:
        retry_after = max(1, int(retry_after_seconds))
        super().__init__(
            message="Too many authentication attempts. Please try again later.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            error_code="rate_limit_exceeded",
            request_id=request_id,
            headers={"Retry-After": str(retry_after)},
        )


class ObjectDetectionError(Exception):
    """Raised when YOLO object detection initialization or inference fails."""


class OCRError(Exception):
    """Raised when PaddleOCR initialization or inference fails."""


class DepthEstimationError(Exception):
    """Raised when Depth Anything V2 initialization or inference fails."""


class ContextFusionError(Exception):
    """Raised when deterministic context fusion fails."""


class VLMError(Exception):
    """Base exception for VLM provider and scene-description failures."""


class VLMUnavailableError(VLMError):
    """Raised when the VLM endpoint or model cannot be reached."""


class VLMTimeoutError(VLMError):
    """Raised when the VLM request or connection times out."""


class VLMResponseError(VLMError):
    """Raised when the VLM returns malformed, coordinate-only, or empty output."""

    def __init__(
        self,
        message: str = "VLM returned an invalid response.",
        reason_code: str = "malformed_response",
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI application."""

    @app.exception_handler(VisionAssistError)
    async def handle_vision_assist_error(
        request: Request,
        exc: VisionAssistError,
    ) -> JSONResponse:
        request_id = exc.request_id or getattr(request.state, "request_id", None)
        logger.warning(
            "Request failed with handled error",
            extra={
                "request_id": request_id,
                "error_code": exc.error_code,
                "status_code": exc.status_code,
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            headers=exc.headers,
            content={
                "request_id": request_id,
                "status": "error",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)

        return JSONResponse(
            status_code=422,
            headers={"X-Request-ID": request_id} if request_id else None,
            content={
                "request_id": request_id,
                "status": "error",
                "error_code": "validation_error",
                "message": "Request validation failed.",
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)

        error_code, message = {
            404: ("not_found", "Not Found"),
            405: ("method_not_allowed", "Method Not Allowed"),
        }.get(exc.status_code, ("http_error", "HTTP request failed."))

        headers = dict(exc.headers or {})
        if request_id:
            headers["X-Request-ID"] = request_id

        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={
                "request_id": request_id,
                "status": "error",
                "error_code": error_code,
                "message": message,
            },
        )
    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled server exception",
            extra={"request_id": request_id},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            headers={"X-Request-ID": request_id} if request_id else None,
            content={
                "request_id": request_id,
                "status": "error",
                "error_code": "internal_server_error",
                "message": "An unexpected internal error occurred.",
            },
        )
