"""Unit tests for Settings validation and environment parsing (issue #80 / BUG-019)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings, _getenv_nonempty

_NUMERIC_ENV_DEFAULTS: dict[str, tuple[str, object]] = {
    "PORT": ("port", 8000),
    "API_TOKEN_TTL_SECONDS": ("api_token_ttl_seconds", 900),
    "AUTH_SESSION_RATE_LIMIT_MAX_ATTEMPTS": ("auth_session_rate_limit_max_attempts", 10),
    "AUTH_SESSION_RATE_LIMIT_WINDOW_SECONDS": ("auth_session_rate_limit_window_seconds", 60),
    "MAX_UPLOAD_SIZE_MB": ("max_upload_size_mb", 10),
    "MAX_IMAGE_PIXELS": ("max_image_pixels", 25_000_000),
    "MAX_IMAGE_WIDTH": ("max_image_width", 8192),
    "MAX_IMAGE_HEIGHT": ("max_image_height", 8192),
    "YOLO_CONFIDENCE_THRESHOLD": ("yolo_confidence_threshold", 0.25),
    "OCR_MIN_CONFIDENCE": ("ocr_min_confidence", 0.0),
    "MAX_CONCURRENT_ANALYSES": ("max_concurrent_analyses", 1),
    "ANALYSIS_QUEUE_TIMEOUT_SECONDS": ("analysis_queue_timeout_seconds", 5.0),
    "DEPTH_INPUT_SIZE": ("depth_input_size", 518),
    "DEPTH_NORM_LOW_PERCENTILE": ("depth_norm_low_percentile", 2.0),
    "DEPTH_NORM_HIGH_PERCENTILE": ("depth_norm_high_percentile", 98.0),
    "DEPTH_NEAR_THRESHOLD": ("depth_near_threshold", 0.65),
    "DEPTH_MIDDLE_THRESHOLD": ("depth_middle_threshold", 0.35),
    "DEPTH_BOX_CENTRAL_FRACTION": ("depth_box_central_fraction", 0.6),
    "FUSION_OCR_CONTAINMENT_THRESHOLD": ("fusion_ocr_containment_threshold", 0.5),
    "FUSION_OCR_IOU_THRESHOLD": ("fusion_ocr_iou_threshold", 0.15),
    "FUSION_SPATIAL_GAP_RATIO": ("fusion_spatial_gap_ratio", 0.05),
    "FUSION_DEPTH_DIFF_THRESHOLD": ("fusion_depth_diff_threshold", 0.1),
    "VLM_TIMEOUT_SECONDS": ("vlm_timeout_seconds", 180.0),
    "VLM_MAX_TOKENS": ("vlm_max_tokens", 160),
    "VLM_TEMPERATURE": ("vlm_temperature", 0.1),
    "VLM_CONTEXT_WINDOW": ("vlm_context_window", 2048),
}


@pytest.fixture
def local_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Isolate from_env() from any developer .env values that affect validation."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("API_DEV_BYPASS_AUTH", "true")
    for name in ("API_AUTH_ENABLED", "API_TOKEN_SIGNING_SECRET", "API_PAIRING_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLM_BASE_URL", "http://localhost:11434")
    for name in _NUMERIC_ENV_DEFAULTS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# --- Threshold ordering ---------------------------------------------------------


def test_default_depth_thresholds_are_valid() -> None:
    settings = Settings()
    assert settings.depth_middle_threshold < settings.depth_near_threshold
    assert settings.depth_norm_low_percentile < settings.depth_norm_high_percentile


@pytest.mark.parametrize(
    ("middle", "near"),
    [(0.7, 0.5), (0.5, 0.5)],
    ids=["inverted", "equal"],
)
def test_depth_middle_threshold_must_be_below_near_threshold(middle: float, near: float) -> None:
    with pytest.raises(ValidationError, match="DEPTH_MIDDLE_THRESHOLD must be less than"):
        Settings(depth_middle_threshold=middle, depth_near_threshold=near)


@pytest.mark.parametrize(
    ("low", "high"),
    [(49.0, 50.5), (10.0, 90.0)],
)
def test_valid_percentile_ordering_is_accepted(low: float, high: float) -> None:
    settings = Settings(depth_norm_low_percentile=low, depth_norm_high_percentile=high)
    assert settings.depth_norm_low_percentile == low
    assert settings.depth_norm_high_percentile == high


def test_valid_custom_depth_threshold_ordering_is_accepted() -> None:
    settings = Settings(depth_middle_threshold=0.2, depth_near_threshold=0.8)
    assert settings.depth_middle_threshold == 0.2
    assert settings.depth_near_threshold == 0.8


def test_inverted_depth_thresholds_from_env_raise_validation_error(local_env) -> None:
    local_env.setenv("DEPTH_NEAR_THRESHOLD", "0.3")
    local_env.setenv("DEPTH_MIDDLE_THRESHOLD", "0.6")
    with pytest.raises(ValidationError, match="DEPTH_MIDDLE_THRESHOLD must be less than"):
        Settings.from_env()


def test_percentile_ordering_validator_rejects_inverted_values() -> None:
    # Field bounds (low < 50 < high) already block most inversions; the model
    # validator is the explicit ordering guarantee, so exercise it directly.
    settings = Settings()
    settings.depth_norm_low_percentile = 60.0
    settings.depth_norm_high_percentile = 40.0
    with pytest.raises(ValueError, match="DEPTH_NORM_LOW_PERCENTILE must be less than"):
        settings._validate_depth_threshold_ordering()


# --- Empty numeric environment variables ---------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   ", "\t"])
def test_getenv_nonempty_falls_back_for_unset_or_blank(monkeypatch, raw) -> None:
    if raw is None:
        monkeypatch.delenv("VA_TEST_VALUE", raising=False)
    else:
        monkeypatch.setenv("VA_TEST_VALUE", raw)
    assert _getenv_nonempty("VA_TEST_VALUE", "42") == "42"


def test_getenv_nonempty_returns_stripped_value(monkeypatch) -> None:
    monkeypatch.setenv("VA_TEST_VALUE", " 9000 ")
    assert _getenv_nonempty("VA_TEST_VALUE", "42") == "9000"


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_numeric_env_vars_fall_back_to_defaults(local_env, blank: str) -> None:
    for name in _NUMERIC_ENV_DEFAULTS:
        local_env.setenv(name, blank)

    settings = Settings.from_env()

    for name, (field, default) in _NUMERIC_ENV_DEFAULTS.items():
        assert getattr(settings, field) == default, name


def test_blank_port_env_falls_back_to_default(local_env) -> None:
    local_env.setenv("PORT", "")
    assert Settings.from_env().port == 8000


def test_non_blank_numeric_env_vars_are_still_honored(local_env) -> None:
    local_env.setenv("PORT", "9001")
    local_env.setenv("DEPTH_NEAR_THRESHOLD", "0.8")
    local_env.setenv("DEPTH_MIDDLE_THRESHOLD", "0.4")
    settings = Settings.from_env()
    assert settings.port == 9001
    assert settings.depth_near_threshold == 0.8
    assert settings.depth_middle_threshold == 0.4


def test_malformed_numeric_env_var_still_fails(local_env) -> None:
    local_env.setenv("PORT", "not-a-number")
    with pytest.raises(ValueError):
        Settings.from_env()
