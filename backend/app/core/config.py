"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_LOCAL_ENVIRONMENTS = frozenset({"development", "dev", "local", "test", "testing"})
load_dotenv(_BACKEND_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse a boolean environment variable string."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    """Parse a comma-separated environment variable into a stripped list."""
    if not value:
        return default
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or default


class Settings(BaseModel):
    """Typed runtime settings for the VisionAssist backend."""

    app_name: str = Field(default="VisionAssist Backend")
    app_version: str = Field(default="0.1.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)

    # API authentication (automatically enabled when api_key is set; required outside local/dev/test)
    api_auth_enabled: bool = Field(default=False)
    api_key: str | None = Field(default=None, repr=False)

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8080",
        ]
    )

    max_upload_size_mb: int = Field(default=10, ge=1, le=100)
    max_image_pixels: int = Field(default=25_000_000, ge=10_000, le=100_000_000)
    max_image_width: int = Field(default=8192, ge=64, le=32768)
    max_image_height: int = Field(default=8192, ge=64, le=32768)
    allowed_content_types: tuple[str, ...] = (
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
    )
    allowed_image_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP")

    # Phase 2: YOLO11n Object Detection (CPU-only)
    yolo_model_path: str = Field(default="yolo11n.pt")
    yolo_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    yolo_device: str = Field(default="cpu")

    # Phase 2: PaddleOCR (CPU-only)
    ocr_language: str = Field(default="en")
    ocr_device: str = Field(default="cpu")
    ocr_enable_mkldnn: bool = Field(default=False)
    ocr_use_doc_orientation_classify: bool = Field(default=False)
    ocr_use_doc_unwarping: bool = Field(default=False)
    ocr_use_textline_orientation: bool = Field(default=False)
    ocr_min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    # Model initialization lifecycle and concurrency
    eager_load_models: bool = Field(default=False)
    max_concurrent_analyses: int = Field(default=1, ge=1, le=8)
    analysis_queue_timeout_seconds: float = Field(default=5.0, ge=0.0, le=300.0)

    # Phase 3: Depth Anything V2 Small (CPU-only)
    depth_model_name: str = Field(default="depth-anything/Depth-Anything-V2-Small-hf")
    depth_cache_dir: str | None = Field(default=None)
    depth_device: str = Field(default="cpu")
    depth_input_size: int = Field(default=518, ge=140, le=1036)
    depth_norm_low_percentile: float = Field(default=2.0, ge=0.0, lt=50.0)
    depth_norm_high_percentile: float = Field(default=98.0, gt=50.0, le=100.0)
    depth_near_threshold: float = Field(default=0.65, gt=0.0, le=1.0)
    depth_middle_threshold: float = Field(default=0.35, ge=0.0, lt=1.0)
    depth_box_central_fraction: float = Field(default=0.6, gt=0.1, le=1.0)
    depth_debug_visualization: bool = Field(default=False)

    # Phase 4: Deterministic Context Fusion
    fusion_ocr_containment_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    fusion_ocr_iou_threshold: float = Field(default=0.15, gt=0.0, le=1.0)
    fusion_spatial_gap_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    fusion_depth_diff_threshold: float = Field(default=0.1, ge=0.0, le=1.0)

    # Phase 5: Vision-Language Model (VLM)
    vlm_enabled: bool = Field(default=True)
    vlm_provider: str = Field(default="ollama")
    vlm_model: str = Field(default="moondream:latest")
    vlm_base_url: str = Field(default="http://localhost:11434")
    vlm_timeout_seconds: float = Field(default=180.0, gt=0.0, le=600.0)
    vlm_max_tokens: int = Field(default=160, ge=16, le=1024)
    vlm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    vlm_context_window: int = Field(default=2048, ge=512, le=32768)

    @field_validator("vlm_provider")
    @classmethod
    def validate_vlm_provider(cls, value: str) -> str:
        """Normalize and validate configured VLM provider."""
        normalized = value.strip().lower()
        if normalized not in {"ollama"}:
            raise ValueError(
                f"Unsupported VLM provider '{value}'. Supported providers: ollama."
            )
        return normalized

    @field_validator("vlm_base_url")
    @classmethod
    def validate_vlm_base_url(cls, value: str) -> str:
        """Normalize VLM base URL and validate scheme."""
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("VLM_BASE_URL must start with 'http://' or 'https://'.")
        return cleaned

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate log level."""
        normalized = value.strip().upper()
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in valid_levels:
            return "INFO"
        return normalized

    @field_validator("yolo_device", "ocr_device", "depth_device")
    @classmethod
    def validate_cpu_only_device(cls, value: str) -> str:
        """Enforce CPU-only execution for Phase 2 inference modules."""
        normalized = value.strip().lower()
        if normalized != "cpu":
            raise ValueError(
                f"Unsupported device '{value}'. VisionAssist requires CPU-only execution ('cpu')."
            )
        return normalized

    @field_validator("api_key", mode="before")
    @classmethod
    def normalize_api_key(cls, value: str | None) -> str | None:
        """Strip whitespace from API_KEY and treat empty values as unset."""
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_api_auth_config(self) -> Settings:
        """Fail closed when auth is enabled or running outside local/dev/test without an API key."""
        normalized_env = self.environment.strip().lower()
        if self.api_auth_enabled and not self.api_key:
            raise ValueError("API_KEY must be configured when API_AUTH_ENABLED is true.")
        if normalized_env not in _LOCAL_ENVIRONMENTS and not self.api_key:
            raise ValueError(
                f"API_KEY must be configured when ENVIRONMENT='{self.environment}'."
            )
        return self

    @property
    def is_api_auth_enabled(self) -> bool:
        """Return True when POST /analyze requires API key / bearer authentication."""
        return self.api_auth_enabled or bool(self.api_key)

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the maximum upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    def resolve_yolo_model_path(self) -> str:
        """Resolve the YOLO weights path, preferring VisionAssist/models/ for bare filenames."""
        configured = Path(self.yolo_model_path)
        if configured.is_absolute() or configured.exists():
            return str(configured)
        if len(configured.parts) == 1:
            models_candidate = _BACKEND_DIR.parent / "models" / configured.name
            return str(models_candidate)
        return str(configured)

    @classmethod
    def from_env(cls) -> Settings:
        """Build a Settings instance from process environment variables."""
        default_origins = [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8080",
        ]
        return cls(
            app_name=os.getenv("APP_NAME", "VisionAssist Backend"),
            app_version=os.getenv("APP_VERSION", "0.1.0"),
            environment=os.getenv("ENVIRONMENT", "development"),
            debug=_parse_bool(os.getenv("DEBUG"), default=False),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            host=os.getenv("HOST", "127.0.0.1"),
            port=int(os.getenv("PORT", "8000")),
            api_auth_enabled=_parse_bool(os.getenv("API_AUTH_ENABLED"), default=False),
            api_key=os.getenv("API_KEY"),
            cors_origins=_parse_csv(os.getenv("CORS_ORIGINS"), default_origins),
            max_upload_size_mb=int(os.getenv("MAX_UPLOAD_SIZE_MB", "10")),
            max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "25000000")),
            max_image_width=int(os.getenv("MAX_IMAGE_WIDTH", "8192")),
            max_image_height=int(os.getenv("MAX_IMAGE_HEIGHT", "8192")),
            yolo_model_path=os.getenv("YOLO_MODEL_PATH", "yolo11n.pt"),
            yolo_confidence_threshold=float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.25")),
            yolo_device=os.getenv("YOLO_DEVICE", "cpu"),
            ocr_language=os.getenv("OCR_LANGUAGE", "en"),
            ocr_device=os.getenv("OCR_DEVICE", "cpu"),
            ocr_enable_mkldnn=_parse_bool(os.getenv("OCR_ENABLE_MKLDNN"), default=False),
            ocr_use_doc_orientation_classify=_parse_bool(
                os.getenv("OCR_USE_DOC_ORIENTATION_CLASSIFY"), default=False
            ),
            ocr_use_doc_unwarping=_parse_bool(os.getenv("OCR_USE_DOC_UNWARPING"), default=False),
            ocr_use_textline_orientation=_parse_bool(
                os.getenv("OCR_USE_TEXTLINE_ORIENTATION"), default=False
            ),
            ocr_min_confidence=float(os.getenv("OCR_MIN_CONFIDENCE", "0.0")),
            eager_load_models=_parse_bool(os.getenv("EAGER_LOAD_MODELS"), default=False),
            max_concurrent_analyses=int(os.getenv("MAX_CONCURRENT_ANALYSES", "1")),
            analysis_queue_timeout_seconds=float(
                os.getenv("ANALYSIS_QUEUE_TIMEOUT_SECONDS", "5.0")
            ),
            depth_model_name=os.getenv(
                "DEPTH_MODEL_NAME", "depth-anything/Depth-Anything-V2-Small-hf"
            ),
            depth_cache_dir=os.getenv("DEPTH_CACHE_DIR") or None,
            depth_device=os.getenv("DEPTH_DEVICE", "cpu"),
            depth_input_size=int(os.getenv("DEPTH_INPUT_SIZE", "518")),
            depth_norm_low_percentile=float(os.getenv("DEPTH_NORM_LOW_PERCENTILE", "2.0")),
            depth_norm_high_percentile=float(os.getenv("DEPTH_NORM_HIGH_PERCENTILE", "98.0")),
            depth_near_threshold=float(os.getenv("DEPTH_NEAR_THRESHOLD", "0.65")),
            depth_middle_threshold=float(os.getenv("DEPTH_MIDDLE_THRESHOLD", "0.35")),
            depth_box_central_fraction=float(os.getenv("DEPTH_BOX_CENTRAL_FRACTION", "0.6")),
            depth_debug_visualization=_parse_bool(
                os.getenv("DEPTH_DEBUG_VISUALIZATION"), default=False
            ),
            fusion_ocr_containment_threshold=float(
                os.getenv("FUSION_OCR_CONTAINMENT_THRESHOLD", "0.5")
            ),
            fusion_ocr_iou_threshold=float(
                os.getenv("FUSION_OCR_IOU_THRESHOLD", "0.15")
            ),
            fusion_spatial_gap_ratio=float(
                os.getenv("FUSION_SPATIAL_GAP_RATIO", "0.05")
            ),
            fusion_depth_diff_threshold=float(
                os.getenv("FUSION_DEPTH_DIFF_THRESHOLD", "0.1")
            ),
            vlm_enabled=_parse_bool(os.getenv("VLM_ENABLED"), default=True),
            vlm_provider=os.getenv("VLM_PROVIDER", "ollama"),
            vlm_model=os.getenv("VLM_MODEL", "moondream:latest"),
            vlm_base_url=os.getenv("VLM_BASE_URL", "http://localhost:11434"),
            vlm_timeout_seconds=float(os.getenv("VLM_TIMEOUT_SECONDS", "180.0")),
            vlm_max_tokens=int(os.getenv("VLM_MAX_TOKENS", "160")),
            vlm_temperature=float(os.getenv("VLM_TEMPERATURE", "0.1")),
            vlm_context_window=int(os.getenv("VLM_CONTEXT_WINDOW", "2048")),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings.from_env()
