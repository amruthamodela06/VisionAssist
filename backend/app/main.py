"""FastAPI application factory and entrypoint."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.core.auth import AuthRateLimiter, extract_bearer_token, verify_session_token
from app.core.concurrency import AnalysisConcurrencyLimiter, warn_if_multiple_workers
from app.core.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError, register_exception_handlers
from app.modules.context_fusion import ContextFusion
from app.modules.depth_estimation import DepthEstimator
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.services.analysis_service import AnalysisService
from app.services.vlm_service import VLMService


class _StructuredFormatter(logging.Formatter):
    """Format log records as single-line structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in (
            "request_id",
            "error_code",
            "status_code",
            "image_format",
            "width",
            "height",
            "object_count",
            "text_count",
            "detection_count",
            "init_time_ms",
            "inference_time_ms",
            "postprocess_time_ms",
            "object_detection_ms",
            "ocr_ms",
            "depth_estimation_ms",
            "depth_postprocess_ms",
            "object_depth_association_ms",
            "context_fusion_ms",
            "vlm_ms",
            "total_analysis_ms",
            "vlm_provider",
            "vlm_model",
            "device",
        ):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(log_level: str) -> None:
    """Configure root logging with structured JSON output."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))

    handler = logging.StreamHandler()
    handler.setFormatter(_StructuredFormatter())

    root_logger.handlers.clear()
    root_logger.addHandler(handler)


def create_app(
    settings: Settings | None = None,
    *,
    object_detector: ObjectDetector | None = None,
    text_recognizer: TextRecognizer | None = None,
    depth_estimator: DepthEstimator | None = None,
    context_fusion: ContextFusion | None = None,
    vlm_service: VLMService | None = None,
) -> FastAPI:
    """Create and configure the VisionAssist FastAPI application."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)

    detector = object_detector or ObjectDetector(settings=active_settings)
    recognizer = text_recognizer or TextRecognizer(settings=active_settings)
    depth = depth_estimator or DepthEstimator(settings=active_settings)
    fusion = context_fusion or ContextFusion(settings=active_settings)
    active_vlm_service = (
        vlm_service
        if vlm_service is not None
        else (VLMService(settings=active_settings) if active_settings.vlm_enabled else None)
    )
    analysis_service = AnalysisService(
        settings=active_settings,
        object_detector=detector,
        text_recognizer=recognizer,
        depth_estimator=depth,
        context_fusion=fusion,
        vlm_service=active_vlm_service,
    )
    analysis_limiter = AnalysisConcurrencyLimiter(
        max_concurrent=active_settings.max_concurrent_analyses,
        timeout_seconds=active_settings.analysis_queue_timeout_seconds,
    )
    auth_rate_limiter = AuthRateLimiter(
        max_attempts=active_settings.auth_session_rate_limit_max_attempts,
        window_seconds=active_settings.auth_session_rate_limit_window_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_settings.validate_startup_security()
        warn_if_multiple_workers()
        analysis_limiter.initialize()
        if active_settings.eager_load_models:
            analysis_service.preload_models()
        try:
            yield
        finally:
            analysis_limiter.close()
            if active_vlm_service is not None:
                active_vlm_service.close()

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        debug=active_settings.debug,
        description="Backend API for VisionAssist scene understanding (Phase 5: VLM Integration).",
        lifespan=lifespan,
    )
    application.state.object_detector = detector
    application.state.text_recognizer = recognizer
    application.state.depth_estimator = depth
    application.state.context_fusion = fusion
    application.state.vlm_service = active_vlm_service
    application.state.analysis_service = analysis_service
    application.state.analysis_limiter = analysis_limiter
    application.state.auth_rate_limiter = auth_rate_limiter
    application.state.settings = active_settings

    # Middleware order (Starlette executes last-registered middleware outermost):
    # CORSMiddleware -> attach_request_id -> enforce_analyze_auth -> router.
    # Running auth before call_next ensures unauthorized requests never buffer
    # multipart upload bodies or trigger AI inference.
    @application.middleware("http")
    async def enforce_analyze_auth(request: Request, call_next) -> Response:
        normalized_path = request.url.path.rstrip("/") or "/"
        if request.method == "POST" and normalized_path == "/analyze":
            if active_settings.is_api_auth_enabled:
                request_id = getattr(request.state, "request_id", None)
                try:
                    token = extract_bearer_token(request.headers.get("authorization"))
                    claims = verify_session_token(token, active_settings)
                    request.state.auth_subject = claims.sub
                except UnauthorizedError as exc:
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
        return await call_next(request)

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next) -> Response:
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID", "Authorization"],
    )

    register_exception_handlers(application)
    application.include_router(api_router)
    return application


app = create_app()
