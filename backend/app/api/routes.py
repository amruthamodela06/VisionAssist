"""HTTP route definitions for VisionAssist backend."""

from __future__ import annotations

import secrets
import uuid

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.core.concurrency import AnalysisConcurrencyLimiter
from app.core.config import Settings
from app.core.exceptions import PayloadTooLargeError, UnauthorizedError
from app.schemas.response import AnalyzeResponse, HealthResponse
from app.services.analysis_service import AnalysisService

router = APIRouter()

_READ_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_analysis_service(request: Request) -> AnalysisService:
    """Return the application's reusable AnalysisService instance."""
    service: AnalysisService | None = getattr(request.app.state, "analysis_service", None)
    if service is None:
        settings = get_app_settings(request)
        service = AnalysisService(settings=settings)
        request.app.state.analysis_service = service
    return service


def get_analysis_limiter(request: Request) -> AnalysisConcurrencyLimiter:
    """Return the process-local analysis concurrency limiter."""
    limiter: AnalysisConcurrencyLimiter | None = getattr(
        request.app.state, "analysis_limiter", None
    )
    if limiter is None:
        settings = get_app_settings(request)
        limiter = AnalysisConcurrencyLimiter(
            max_concurrent=settings.max_concurrent_analyses,
            timeout_seconds=settings.analysis_queue_timeout_seconds,
        )
        request.app.state.analysis_limiter = limiter
    return limiter


async def _read_upload_bounded(
    upload: UploadFile,
    max_bytes: int,
    max_mb: int,
    request_id: str,
) -> bytes:
    """Read an uploaded file in chunks, aborting early if it exceeds max_bytes."""
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await upload.read(_READ_CHUNK_SIZE)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise PayloadTooLargeError(max_size_mb=max_mb, request_id=request_id)
        chunks.append(chunk)
    return b"".join(chunks)


def _constant_time_equals(provided: str, expected: str) -> bool:
    """Compare credential strings in constant time without failing on non-ASCII input."""
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def verify_api_auth(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> None:
    """Enforce API-key / bearer token auth on protected routes when configured."""
    if not settings.is_api_auth_enabled:
        return

    expected_key = settings.api_key
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    if not expected_key:
        raise UnauthorizedError(message="Authentication is misconfigured.", request_id=request_id)

    authorization = request.headers.get("Authorization")
    x_api_key = request.headers.get("X-API-Key")

    provided_any = False
    if authorization is not None:
        provided_any = True
        parts = authorization.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise UnauthorizedError(message="Invalid authorization credentials.", request_id=request_id)
        if not _constant_time_equals(parts[1].strip(), expected_key):
            raise UnauthorizedError(message="Invalid API credentials.", request_id=request_id)

    if x_api_key is not None:
        provided_any = True
        if not _constant_time_equals(x_api_key.strip(), expected_key):
            raise UnauthorizedError(message="Invalid API credentials.", request_id=request_id)

    if not provided_any:
        raise UnauthorizedError(message="Authentication required.", request_id=request_id)


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return service health status and version metadata."""
    return HealthResponse(
        status="healthy",
        service=settings.app_name,
        version=settings.app_version,
    )


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    tags=["Analysis"],
    dependencies=[Depends(verify_api_auth)],
)
async def analyze_image(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPEG, JPG, PNG, or WebP)."),
    settings: Settings = Depends(get_app_settings),
    service: AnalysisService = Depends(get_analysis_service),
    limiter: AnalysisConcurrencyLimiter = Depends(get_analysis_limiter),
) -> AnalyzeResponse:
    """Validate an uploaded image and run the AI scene-analysis pipeline without blocking the event loop."""
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    content_type = file.content_type

    try:
        service.validate_content_type(content_type, request_id)
        image_bytes = await _read_upload_bounded(
            upload=file,
            max_bytes=settings.max_upload_size_bytes,
            max_mb=settings.max_upload_size_mb,
            request_id=request_id,
        )
    finally:
        await file.close()

    prepared_image = await run_in_threadpool(
        service.prepare_image,
        image_bytes,
        content_type,
        request_id,
    )

    async with limiter.acquire_slot(request_id=request_id):
        return await run_in_threadpool(
            service.analyze_image,
            image_bytes=image_bytes,
            content_type=content_type,
            request_id=request_id,
            prepared_image=prepared_image,
        )
