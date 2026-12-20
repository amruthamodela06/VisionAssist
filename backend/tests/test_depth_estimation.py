"""Unit tests for Depth Anything V2 Small depth estimation (offline, mocked)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from app.core.config import Settings
from app.core.exceptions import DepthEstimationError
from app.modules.depth_estimation import (
    DepthEstimator,
    associate_objects_with_depth,
    normalize_relative_depth_map,
)


@dataclass
class _FakeDepthOutput:
    predicted_depth: torch.Tensor


class _FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, images: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        self.calls.append({"size": kwargs.get("size")})
        return {"pixel_values": torch.zeros((1, 3, 518, 518), dtype=torch.float32)}


class _FakeDepthModel:
    def __init__(self, raw_depth_tensor: torch.Tensor | None = None) -> None:
        self.device_calls: list[str] = []
        self.eval_called = False
        self.forward_calls = 0
        self._raw_depth_tensor = raw_depth_tensor

    def to(self, device: str) -> _FakeDepthModel:
        self.device_calls.append(device)
        return self

    def eval(self) -> _FakeDepthModel:
        self.eval_called = True
        return self

    def __call__(self, **kwargs: Any) -> _FakeDepthOutput:
        self.forward_calls += 1
        if self._raw_depth_tensor is not None:
            return _FakeDepthOutput(predicted_depth=self._raw_depth_tensor)
        # Synthetic gradient: left half is nearer (larger), right half is farther (smaller)
        grad = torch.linspace(8.0, 1.0, steps=64).repeat(64, 1).unsqueeze(0)
        return _FakeDepthOutput(predicted_depth=grad)


def test_depth_model_initializes_once_and_reuses_instance() -> None:
    """Verify load_model initializes processor and model once across calls."""
    factory_calls: list[tuple[str, str | None]] = []
    fake_proc = _FakeProcessor()
    fake_model = _FakeDepthModel()

    def _factory(name: str, cache_dir: str | None) -> tuple[Any, Any]:
        factory_calls.append((name, cache_dir))
        return fake_proc, fake_model

    estimator = DepthEstimator(pipeline_factory=_factory)
    assert estimator.is_loaded is False

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    estimator.estimate(img)
    estimator.estimate(img)

    assert estimator.is_loaded is True
    assert estimator.init_time_ms is not None and estimator.init_time_ms >= 0.0
    assert estimator.last_inference_time_ms is not None
    assert estimator.last_postprocess_time_ms is not None
    assert len(factory_calls) == 1
    assert fake_model.forward_calls == 2


def test_depth_successful_estimation_dimensions_and_finite_values() -> None:
    """Verify depth output matches original image dimensions and is finite in [0, 1]."""
    fake_model = _FakeDepthModel()
    estimator = DepthEstimator(pipeline_factory=lambda *_: (_FakeProcessor(), fake_model))
    img = np.zeros((358, 409, 3), dtype=np.uint8)

    result = estimator.estimate(img)

    assert result.width == 409
    assert result.height == 358
    assert result.raw_depth_map.shape == (358, 409)
    assert result.normalized_depth_map.shape == (358, 409)
    assert np.all(np.isfinite(result.normalized_depth_map))
    assert 0.0 <= result.minimum <= result.maximum <= 1.0
    assert set(result.summary.keys()) == {
        "near_region_ratio",
        "middle_region_ratio",
        "far_region_ratio",
    }


def test_depth_handles_isolated_nan_and_inf_values() -> None:
    """Verify isolated NaN/Inf values in model output are sanitized cleanly."""
    raw = torch.full((1, 32, 32), 4.0)
    raw[0, 0, 0] = float("nan")
    raw[0, 1, 1] = float("inf")
    raw[0, 16:, :] = 1.0
    fake_model = _FakeDepthModel(raw_depth_tensor=raw)
    estimator = DepthEstimator(pipeline_factory=lambda *_: (_FakeProcessor(), fake_model))

    result = estimator.estimate(np.zeros((100, 120, 3), dtype=np.uint8))

    assert np.all(np.isfinite(result.normalized_depth_map))


def test_normalize_constant_depth_map_and_invalid_inputs() -> None:
    """Verify constant depth maps do not divide by zero and invalid maps raise."""
    constant = np.full((50, 60), 3.14, dtype=np.float32)
    norm = normalize_relative_depth_map(constant)
    assert norm.shape == (50, 60)
    assert np.all(np.isfinite(norm))
    assert np.allclose(norm, 0.5)

    with pytest.raises(DepthEstimationError):
        normalize_relative_depth_map(np.array([]))

    with pytest.raises(DepthEstimationError):
        normalize_relative_depth_map(np.full((10, 10), np.nan))


def test_depth_preserves_near_far_ordering() -> None:
    """Verify larger raw Depth Anything values map to higher normalized (near) scores."""
    raw = np.array(
        [
            [9.0, 9.0, 1.0, 1.0],
            [9.0, 9.0, 1.0, 1.0],
            [5.0, 5.0, 5.0, 5.0],
            [5.0, 5.0, 5.0, 5.0],
        ],
        dtype=np.float32,
    )
    norm = normalize_relative_depth_map(raw, low_percentile=0.0, high_percentile=100.0)

    assert norm[0, 0] > norm[2, 0] > norm[0, 3]
    assert np.isclose(norm[0, 0], 1.0)
    assert np.isclose(norm[0, 3], 0.0)


def test_depth_cpu_configuration_enforced() -> None:
    """Verify CPU device and eval() mode are enforced."""
    fake_model = _FakeDepthModel()
    settings = Settings(depth_device="cpu", depth_input_size=518)
    estimator = DepthEstimator(
        settings=settings,
        pipeline_factory=lambda *_: (_FakeProcessor(), fake_model),
    )
    estimator.load_model()

    assert estimator.device == "cpu"
    assert fake_model.device_calls == ["cpu"]
    assert fake_model.eval_called is True

    with pytest.raises(ValueError):
        DepthEstimator(device="cuda", pipeline_factory=lambda *_: (_FakeProcessor(), fake_model))


def test_depth_initialization_and_inference_failures_and_invalid_image() -> None:
    """Verify init, inference, and invalid image errors raise DepthEstimationError."""

    def _failing_factory(*_: Any) -> tuple[Any, Any]:
        raise OSError("Weights unavailable")

    failing_init = DepthEstimator(pipeline_factory=_failing_factory)
    with pytest.raises(DepthEstimationError, match="Failed to initialize"):
        failing_init.estimate(np.zeros((100, 100, 3), dtype=np.uint8))

    class _CrashingModel(_FakeDepthModel):
        def __call__(self, **kwargs: Any) -> Any:
            raise RuntimeError("Forward pass failed")

    failing_inf = DepthEstimator(
        pipeline_factory=lambda *_: (_FakeProcessor(), _CrashingModel())
    )
    with pytest.raises(DepthEstimationError, match="inference failed"):
        failing_inf.estimate(np.zeros((100, 100, 3), dtype=np.uint8))

    valid_est = DepthEstimator(
        pipeline_factory=lambda *_: (_FakeProcessor(), _FakeDepthModel())
    )
    with pytest.raises(DepthEstimationError, match="Invalid image"):
        valid_est.estimate(np.array([]))


def test_associate_objects_with_depth_and_edge_cases() -> None:
    """Verify central-box median association, empty lists, and invalid boxes."""
    depth_map = np.zeros((100, 100), dtype=np.float32)
    depth_map[10:50, 10:50] = 0.85  # near object
    depth_map[60:90, 60:90] = 0.20  # far object
    depth_map[0:10, 80:100] = np.nan  # invalid region

    objects = [
        {
            "label": "person",
            "confidence": 0.94,
            "bounding_box": {"x1": 10, "y1": 10, "x2": 50, "y2": 50},
        },
        {
            "label": "car",
            "confidence": 0.81,
            "bounding_box": {"x1": 60, "y1": 60, "x2": 90, "y2": 90},
        },
        {
            "label": "broken_box",
            "confidence": 0.5,
            "bounding_box": {"x1": 200, "y1": 200, "x2": 250, "y2": 250},
        },
        {
            "label": "nan_box",
            "confidence": 0.4,
            "bounding_box": {"x1": 80, "y1": 0, "x2": 100, "y2": 10},
        },
    ]

    associated = associate_objects_with_depth(objects, depth_map)

    assert associated[0]["relative_depth"] == {"value": 0.85, "category": "near"}
    assert associated[1]["relative_depth"] == {"value": 0.2, "category": "far"}
    assert associated[2]["relative_depth"] is None
    assert associated[3]["relative_depth"] is None
    assert associate_objects_with_depth([], depth_map) == []


@pytest.mark.parametrize(("height", "width"), [(1, 10), (10, 1), (1, 1)])
def test_depth_preserves_2d_shape_for_narrow_images(height: int, width: int) -> None:
    """Verify 1xN, Nx1, and 1x1 images preserve a 2D (height, width) depth map."""
    fake_model = _FakeDepthModel()
    estimator = DepthEstimator(pipeline_factory=lambda *_: (_FakeProcessor(), fake_model))
    img = np.zeros((height, width, 3), dtype=np.uint8)

    result = estimator.estimate(img)

    assert result.width == width
    assert result.height == height
    assert result.raw_depth_map.ndim == 2
    assert result.raw_depth_map.shape == (height, width)
    assert result.normalized_depth_map.ndim == 2
    assert result.normalized_depth_map.shape == (height, width)
    assert np.all(np.isfinite(result.normalized_depth_map))


# --- BUG-020 (#81): debug visualization never fails depth estimation ----------

import app.modules.depth_estimation as depth_module  # noqa: E402


def _debug_estimator() -> DepthEstimator:
    return DepthEstimator(
        settings=Settings(depth_debug_visualization=True),
        pipeline_factory=lambda *_: (_FakeProcessor(), _FakeDepthModel()),
    )


def test_depth_debug_imwrite_false_is_logged_not_raised(monkeypatch, tmp_path, caplog) -> None:
    monkeypatch.setattr(depth_module, "_DEBUG_OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(depth_module.cv2, "imwrite", lambda *_args, **_kw: False)

    with caplog.at_level("WARNING", logger="visionassist.depth_estimation"):
        result = _debug_estimator().estimate(np.zeros((48, 64, 3), dtype=np.uint8))

    assert result.normalized_depth_map.shape == (48, 64)
    assert "debug visualization write failed" in caplog.text


def test_depth_debug_imwrite_exception_is_logged_not_raised(monkeypatch, tmp_path, caplog) -> None:
    monkeypatch.setattr(depth_module, "_DEBUG_OUTPUT_DIR", tmp_path)

    def _boom(*_args: Any, **_kw: Any) -> bool:
        raise OSError("disk full")

    monkeypatch.setattr(depth_module.cv2, "imwrite", _boom)

    with caplog.at_level("WARNING", logger="visionassist.depth_estimation"):
        result = _debug_estimator().estimate(np.zeros((48, 64, 3), dtype=np.uint8))

    assert result.width == 64 and result.height == 48
    assert "could not be saved" in caplog.text


def test_depth_debug_unwritable_output_dir_does_not_fail(monkeypatch, tmp_path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setattr(depth_module, "_DEBUG_OUTPUT_DIR", blocker / "outputs")

    result = _debug_estimator().estimate(np.zeros((48, 64, 3), dtype=np.uint8))
    assert result.summary is not None


def test_depth_debug_visualizations_are_bounded(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(depth_module, "_DEBUG_OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(depth_module, "_MAX_DEBUG_VISUALIZATIONS", 3)
    unrelated = tmp_path / "keep_me.png"
    unrelated.write_bytes(b"not a depth map")

    estimator = _debug_estimator()
    for _ in range(6):
        estimator.estimate(np.zeros((16, 16, 3), dtype=np.uint8))

    assert len(list(tmp_path.glob("depth_*.png"))) == 3
    assert unrelated.exists()


def test_depth_debug_disabled_writes_nothing(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(depth_module, "_DEBUG_OUTPUT_DIR", tmp_path)
    estimator = DepthEstimator(
        pipeline_factory=lambda *_: (_FakeProcessor(), _FakeDepthModel()),
    )
    estimator.estimate(np.zeros((16, 16, 3), dtype=np.uint8))
    assert list(tmp_path.iterdir()) == []
