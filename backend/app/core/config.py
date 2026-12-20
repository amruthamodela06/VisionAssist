"""Application configuration loaded from environment variables."""

from __future__ import annotations

import hmac
import os
from functools import lru_cache
from pathlib import Path
from ipaddress import ip_address
from urllib.parse import urlsplit

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, ValidationInfo, field_validator, model_validator

_BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_BACKEND_DIR / ".env")
_LOCAL_ENVIRONMENTS = frozenset({"development", "dev", "local", "test", "testing"})
_MIN_SECRET_LENGTH = 32
_PLACEHOLDER_SECRET_MARKERS = (
    "replace-with",
    "changeme",
    "placeholder",
    "example-secret",
    "your-secret",
)


def _getenv_nonempty(name: str, default: str) -> str:
    """Return an environment variable, falling back to default when unset or blank.

    Guards numeric settings against values such as ``PORT=""`` that would otherwise
    crash ``int()``/``float()`` parsing at import time (issue #80 / BUG-019).
    """
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse a boolean environment variable string."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_optional_bool(value: str | None) -> bool | None:
    """Parse an optional boolean environment variable, returning None when blank."""
    if value is None or not value.strip():
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean environment value '{value}'.")


def _parse_optional_secret(value: str | None) -> SecretStr | None:
    """Parse an optional secret environment variable without retaining whitespace."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return SecretStr(stripped)


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    """Parse a comma-separated environment variable into a stripped list."""
    if not value:
        return default
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or default

def normalize_vlm_base_url(
    value: str, *, allow_insecure_http: bool = False
) -> str:
    cleaned = value.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    host = parsed.hostname

    if parsed.scheme not in {"http", "https"} or not host:
        raise ValueError("VLM_BASE_URL must be a valid HTTP or HTTPS URL.")

    is_local = host in {"localhost", "host.docker.internal"}

    try:
        is_local = is_local or ip_address(host).is_loopback
    except ValueError:
        pass

    if parsed.scheme == "http" and not is_local and not allow_insecure_http:
        raise ValueError(
            "Remote VLM_BASE_URL requires HTTPS or "
            "VLM_ALLOW_INSECURE_HTTP=true."
        )

    return cleaned


class Settings(BaseModel):
    """Typed runtime settings for the VisionAssist backend."""

    app_name: str = Field(default="VisionAssist Backend")
    app_version: str = Field(default="0.1.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)

    # API Authentication & Session Security (issue #66 / BUG-005)
    api_auth_enabled: bool | None = Field(default=None)
    api_dev_bypass_auth: bool = Field(default=False)
    api_token_signing_secret: SecretStr | None = Field(default=None, repr=False)
    api_pairing_secret: SecretStr | None = Field(default=None, repr=False)
    api_token_ttl_seconds: int = Field(default=900, ge=60, le=3600)
    api_token_issuer: str = Field(default="visionassist-backend", min_length=1, max_length=128)
    api_token_audience: str = Field(default="visionassist-mobile", min_length=1, max_length=128)
    auth_session_rate_limit_max_attempts: int = Field(default=10, ge=1, le=1000)
    auth_session_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    trust_proxy_headers: bool = Field(default=False)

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
    vlm_allow_insecure_http: bool = Field(default=False)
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
    def validate_vlm_base_url(cls, value: str, info: ValidationInfo) -> str:
        return normalize_vlm_base_url(
            value,
            allow_insecure_http=info.data.get("vlm_allow_insecure_http", False),
        )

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

    @property
    def is_local_environment(self) -> bool:
        """Return whether ENVIRONMENT designates local development or test execution."""
        return self.environment.strip().lower() in _LOCAL_ENVIRONMENTS

    @property
    def is_api_auth_enabled(self) -> bool:
        """Return whether Bearer authentication is active for protected endpoints."""
        if self.is_local_environment and self.api_dev_bypass_auth and self.api_auth_enabled is not True:
            return False
        return True

    def validate_auth_secrets(self) -> None:
        """Ensure signing and pairing secrets are configured, strong, and distinct."""
        signing = self.api_token_signing_secret.get_secret_value().strip() if self.api_token_signing_secret else ""
        pairing = self.api_pairing_secret.get_secret_value().strip() if self.api_pairing_secret else ""
        for env_name, raw in (
            ("API_TOKEN_SIGNING_SECRET", signing),
            ("API_PAIRING_SECRET", pairing),
        ):
            if len(raw) < _MIN_SECRET_LENGTH:
                raise ValueError(
                    f"{env_name} must be configured with at least {_MIN_SECRET_LENGTH} characters."
                )
            lowered = raw.lower()
            if any(marker in lowered for marker in _PLACEHOLDER_SECRET_MARKERS):
                raise ValueError(f"{env_name} cannot use a placeholder value.")
        if hmac.compare_digest(signing.encode("utf-8"), pairing.encode("utf-8")):
            raise ValueError(
                "API_TOKEN_SIGNING_SECRET and API_PAIRING_SECRET must be distinct values."
            )

    def validate_startup_security(self) -> None:
        """Fail closed at startup unless valid auth secrets or explicit local dev bypass exist."""
        if self.is_api_auth_enabled:
            self.validate_auth_secrets()

    @model_validator(mode="after")
    def _validate_security_policy(self) -> Settings:
        normalized_env = self.environment.strip().lower()
        if not normalized_env:
            raise ValueError("ENVIRONMENT must be non-empty.")
        self.environment = normalized_env

        if self.api_dev_bypass_auth and self.api_auth_enabled is True:
            raise ValueError("API_DEV_BYPASS_AUTH cannot be combined with API_AUTH_ENABLED=true.")

        if not self.is_local_environment:
            if self.api_dev_bypass_auth:
                raise ValueError(
                    "API_DEV_BYPASS_AUTH is forbidden outside local development/test environments."
                )
            if self.api_auth_enabled is False:
                raise ValueError(
                    "API_AUTH_ENABLED=false is forbidden outside local development/test environments."
                )
            if any(origin.strip() == "*" for origin in self.cors_origins):
                raise ValueError("Wildcard CORS origins ('*') are forbidden in non-local deployments.")
            self.validate_auth_secrets()
        elif self.api_auth_enabled is True or (
            self.api_token_signing_secret is not None or self.api_pairing_secret is not None
        ):
            self.validate_auth_secrets()

        return self

    @model_validator(mode="after")
    def _validate_depth_threshold_ordering(self) -> Settings:
        """Reject inverted depth thresholds and normalization percentiles (BUG-019)."""
        if self.depth_middle_threshold >= self.depth_near_threshold:
            raise ValueError(
                "DEPTH_MIDDLE_THRESHOLD must be less than DEPTH_NEAR_THRESHOLD "
                f"(got middle={self.depth_middle_threshold}, near={self.depth_near_threshold})."
            )
        if self.depth_norm_low_percentile >= self.depth_norm_high_percentile:
            raise ValueError(
                "DEPTH_NORM_LOW_PERCENTILE must be less than DEPTH_NORM_HIGH_PERCENTILE "
                f"(got low={self.depth_norm_low_percentile}, "
                f"high={self.depth_norm_high_percentile})."
            )
        return self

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
            port=int(_getenv_nonempty("PORT", "8000")),
            api_auth_enabled=_parse_optional_bool(os.getenv("API_AUTH_ENABLED")),
            api_dev_bypass_auth=_parse_bool(os.getenv("API_DEV_BYPASS_AUTH"), default=False),
            api_token_signing_secret=_parse_optional_secret(
                os.getenv("API_TOKEN_SIGNING_SECRET")
            ),
            api_pairing_secret=_parse_optional_secret(os.getenv("API_PAIRING_SECRET")),
            api_token_ttl_seconds=int(_getenv_nonempty("API_TOKEN_TTL_SECONDS", "900")),
            api_token_issuer=os.getenv("API_TOKEN_ISSUER", "visionassist-backend"),
            api_token_audience=os.getenv("API_TOKEN_AUDIENCE", "visionassist-mobile"),
            auth_session_rate_limit_max_attempts=int(_getenv_nonempty("AUTH_SESSION_RATE_LIMIT_MAX_ATTEMPTS", "10")
            ),
            auth_session_rate_limit_window_seconds=int(_getenv_nonempty("AUTH_SESSION_RATE_LIMIT_WINDOW_SECONDS", "60")
            ),
            trust_proxy_headers=_parse_bool(os.getenv("TRUST_PROXY_HEADERS"), default=False),
            cors_origins=_parse_csv(os.getenv("CORS_ORIGINS"), default_origins),
            max_upload_size_mb=int(_getenv_nonempty("MAX_UPLOAD_SIZE_MB", "10")),
            max_image_pixels=int(_getenv_nonempty("MAX_IMAGE_PIXELS", "25000000")),
            max_image_width=int(_getenv_nonempty("MAX_IMAGE_WIDTH", "8192")),
            max_image_height=int(_getenv_nonempty("MAX_IMAGE_HEIGHT", "8192")),
            yolo_model_path=os.getenv("YOLO_MODEL_PATH", "yolo11n.pt"),
            yolo_confidence_threshold=float(_getenv_nonempty("YOLO_CONFIDENCE_THRESHOLD", "0.25")),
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
            ocr_min_confidence=float(_getenv_nonempty("OCR_MIN_CONFIDENCE", "0.0")),
            eager_load_models=_parse_bool(os.getenv("EAGER_LOAD_MODELS"), default=False),
            max_concurrent_analyses=int(_getenv_nonempty("MAX_CONCURRENT_ANALYSES", "1")),
            analysis_queue_timeout_seconds=float(_getenv_nonempty("ANALYSIS_QUEUE_TIMEOUT_SECONDS", "5.0")
            ),
            depth_model_name=os.getenv(
                "DEPTH_MODEL_NAME", "depth-anything/Depth-Anything-V2-Small-hf"
            ),
            depth_cache_dir=os.getenv("DEPTH_CACHE_DIR") or None,
            depth_device=os.getenv("DEPTH_DEVICE", "cpu"),
            depth_input_size=int(_getenv_nonempty("DEPTH_INPUT_SIZE", "518")),
            depth_norm_low_percentile=float(_getenv_nonempty("DEPTH_NORM_LOW_PERCENTILE", "2.0")),
            depth_norm_high_percentile=float(_getenv_nonempty("DEPTH_NORM_HIGH_PERCENTILE", "98.0")),
            depth_near_threshold=float(_getenv_nonempty("DEPTH_NEAR_THRESHOLD", "0.65")),
            depth_middle_threshold=float(_getenv_nonempty("DEPTH_MIDDLE_THRESHOLD", "0.35")),
            depth_box_central_fraction=float(_getenv_nonempty("DEPTH_BOX_CENTRAL_FRACTION", "0.6")),
            depth_debug_visualization=_parse_bool(
                os.getenv("DEPTH_DEBUG_VISUALIZATION"), default=False
            ),
            fusion_ocr_containment_threshold=float(_getenv_nonempty("FUSION_OCR_CONTAINMENT_THRESHOLD", "0.5")
            ),
            fusion_ocr_iou_threshold=float(_getenv_nonempty("FUSION_OCR_IOU_THRESHOLD", "0.15")
            ),
            fusion_spatial_gap_ratio=float(_getenv_nonempty("FUSION_SPATIAL_GAP_RATIO", "0.05")
            ),
            fusion_depth_diff_threshold=float(_getenv_nonempty("FUSION_DEPTH_DIFF_THRESHOLD", "0.1")
            ),
            vlm_enabled=_parse_bool(os.getenv("VLM_ENABLED"), default=True),
            vlm_provider=os.getenv("VLM_PROVIDER", "ollama"),
            vlm_model=os.getenv("VLM_MODEL", "moondream:latest"),
            vlm_base_url=os.getenv("VLM_BASE_URL", "http://localhost:11434"),
                vlm_allow_insecure_http=_parse_bool(
                os.getenv("VLM_ALLOW_INSECURE_HTTP"), default=False
            ),
            vlm_timeout_seconds=float(_getenv_nonempty("VLM_TIMEOUT_SECONDS", "180.0")),
            vlm_max_tokens=int(_getenv_nonempty("VLM_MAX_TOKENS", "160")),
            vlm_temperature=float(_getenv_nonempty("VLM_TEMPERATURE", "0.1")),
            vlm_context_window=int(_getenv_nonempty("VLM_CONTEXT_WINDOW", "2048")),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings.from_env()
