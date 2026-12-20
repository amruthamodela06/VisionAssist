"""Monocular depth estimation module (Phase 3: Depth Anything V2 Small on CPU).

Output convention (verified against ``depth-anything/Depth-Anything-V2-Small-hf``):
- The model predicts relative inverse-depth-like disparity where **larger**
  values indicate **nearer** surfaces and **smaller** values indicate **farther**
  surfaces.
- Normalization maps the clipped range to ``[0.0, 1.0]`` while preserving this
  ordering: ``1.0`` = nearest, ``0.0`` = farthest.
- These are relative scores within a single image, NOT physical distances in
  metres or centimetres.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.core.config import Settings
from app.core.exceptions import DepthEstimationError

logger = logging.getLogger("visionassist.depth_estimation")

# Debug visualizations (DEPTH_DEBUG_VISUALIZATION=true) are capped so a long-running
# backend cannot fill the disk (issue #81 / BUG-020).
_DEBUG_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"
_DEBUG_FILE_PREFIX = "depth_"
_MAX_DEBUG_VISUALIZATIONS = 50


@dataclass(slots=True)
class DepthEstimationResult:
    """In-memory depth estimation output including raw and normalized maps."""

    raw_depth_map: np.ndarray
    normalized_depth_map: np.ndarray
    width: int
    height: int
    minimum: float
    maximum: float
    summary: dict[str, float]
    inference_time_ms: float
    postprocess_time_ms: float


def _default_pipeline_factory(
    model_name: str,
    cache_dir: str | None = None,
) -> tuple[Any, Any]:
    """Import Transformers lazily and load Depth Anything V2 Small on CPU."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    load_kwargs: dict[str, Any] = {}
    if cache_dir:
        load_kwargs["cache_dir"] = cache_dir

    processor = AutoImageProcessor.from_pretrained(model_name, **load_kwargs)
    model = AutoModelForDepthEstimation.from_pretrained(model_name, **load_kwargs)
    model.to("cpu")
    model.eval()
    return processor, model


def normalize_relative_depth_map(
    depth_map: np.ndarray,
    *,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """Normalize a 2D relative depth map to finite values in ``[0.0, 1.0]``.

    Preserves Depth Anything V2's near/far ordering where larger values represent
    nearer regions (``1.0`` = nearest, ``0.0`` = farthest). Constant maps return
    a uniform ``0.5`` array without division-by-zero errors.
    """
    if not isinstance(depth_map, np.ndarray) or depth_map.ndim != 2 or depth_map.size == 0:
        raise DepthEstimationError("Invalid depth map: expected a non-empty 2D array.")

    arr = np.asarray(depth_map, dtype=np.float32)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        raise DepthEstimationError("Depth map contains no finite values.")

    finite_values = arr[finite_mask]
    if not np.all(finite_mask):
        fill_value = float(np.median(finite_values))
        arr = np.where(finite_mask, arr, fill_value)
        finite_values = arr

    low = float(np.percentile(finite_values, low_percentile))
    high = float(np.percentile(finite_values, high_percentile))

    if not np.isfinite(low) or not np.isfinite(high) or (high - low) <= 1e-8:
        return np.full(arr.shape, 0.5, dtype=np.float32)

    clipped = np.clip(arr, low, high)
    normalized = (clipped - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def classify_depth_category(
    value: float,
    *,
    near_threshold: float = 0.65,
    middle_threshold: float = 0.35,
) -> Literal["near", "middle", "far"]:
    """Classify a normalized relative depth score (1.0=near, 0.0=far)."""
    if value >= near_threshold:
        return "near"
    if value >= middle_threshold:
        return "middle"
    return "far"


def summarize_depth_regions(
    normalized_depth: np.ndarray,
    *,
    near_threshold: float = 0.65,
    middle_threshold: float = 0.35,
) -> dict[str, float]:
    """Compute pixel ratios for near, middle, and far regions in a normalized map."""
    if normalized_depth.size == 0:
        return {
            "near_region_ratio": 0.0,
            "middle_region_ratio": 0.0,
            "far_region_ratio": 0.0,
        }

    total = float(normalized_depth.size)
    near_count = float(np.sum(normalized_depth >= near_threshold))
    middle_count = float(
        np.sum((normalized_depth >= middle_threshold) & (normalized_depth < near_threshold))
    )
    far_count = float(np.sum(normalized_depth < middle_threshold))

    return {
        "near_region_ratio": round(near_count / total, 4),
        "middle_region_ratio": round(middle_count / total, 4),
        "far_region_ratio": round(far_count / total, 4),
    }


def associate_objects_with_depth(
    objects: list[dict[str, Any]],
    normalized_depth: np.ndarray,
    *,
    central_fraction: float = 0.6,
    near_threshold: float = 0.65,
    middle_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Attach median central-region relative depth to each detected object.

    Preserves all existing fields on each object dict and sets
    ``relative_depth`` to ``None`` if a bounding box is invalid, out of bounds,
    or contains no finite depth values.
    """
    if not objects:
        return []

    if not isinstance(normalized_depth, np.ndarray) or normalized_depth.ndim != 2:
        return [{**obj, "relative_depth": None} for obj in objects]

    height, width = normalized_depth.shape
    enriched: list[dict[str, Any]] = []

    for obj in objects:
        bbox = obj.get("bounding_box") or {}
        try:
            raw_x1 = int(bbox["x1"])
            raw_y1 = int(bbox["y1"])
            raw_x2 = int(bbox["x2"])
            raw_y2 = int(bbox["y2"])
        except (KeyError, TypeError, ValueError):
            enriched.append({**obj, "relative_depth": None})
            continue

        x1 = max(0, min(raw_x1, width))
        y1 = max(0, min(raw_y1, height))
        x2 = max(0, min(raw_x2, width))
        y2 = max(0, min(raw_y2, height))

        if x2 <= x1 or y2 <= y1:
            enriched.append({**obj, "relative_depth": None})
            continue

        box_w = x2 - x1
        box_h = y2 - y1
        if box_w >= 3 and box_h >= 3 and 0.0 < central_fraction < 1.0:
            margin_x = int((box_w * (1.0 - central_fraction)) / 2.0)
            margin_y = int((box_h * (1.0 - central_fraction)) / 2.0)
            cx1 = min(x2 - 1, x1 + margin_x)
            cy1 = min(y2 - 1, y1 + margin_y)
            cx2 = max(cx1 + 1, x2 - margin_x)
            cy2 = max(cy1 + 1, y2 - margin_y)
            region = normalized_depth[cy1:cy2, cx1:cx2]
        else:
            region = normalized_depth[y1:y2, x1:x2]

        finite_vals = region[np.isfinite(region)]
        if finite_vals.size == 0:
            full_region = normalized_depth[y1:y2, x1:x2]
            finite_vals = full_region[np.isfinite(full_region)]

        if finite_vals.size == 0:
            enriched.append({**obj, "relative_depth": None})
            continue

        median_val = float(np.clip(np.median(finite_vals), 0.0, 1.0))
        rounded_val = round(median_val, 4)
        category = classify_depth_category(
            rounded_val,
            near_threshold=near_threshold,
            middle_threshold=middle_threshold,
        )
        enriched.append(
            {
                **obj,
                "relative_depth": {
                    "value": rounded_val,
                    "category": category,
                },
            }
        )

    return enriched


class DepthEstimator:
    """CPU-only Depth Anything V2 Small estimator with reusable lazy-loaded model."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model_name: str | None = None,
        cache_dir: str | None = None,
        device: str | None = None,
        input_size: int | None = None,
        pipeline_factory: Callable[[str, str | None], tuple[Any, Any]] | None = None,
    ) -> None:
        active_settings = settings or Settings()
        self._settings = active_settings
        self._model_name = (
            model_name if model_name is not None else active_settings.depth_model_name
        )
        self._cache_dir = (
            cache_dir if cache_dir is not None else active_settings.depth_cache_dir
        )
        resolved_device = (
            device if device is not None else active_settings.depth_device
        ).strip().lower()
        if resolved_device != "cpu":
            raise ValueError(
                f"Unsupported depth device '{resolved_device}'. Only 'cpu' is allowed."
            )
        self._device = resolved_device
        self._input_size = (
            input_size if input_size is not None else active_settings.depth_input_size
        )
        self._pipeline_factory = pipeline_factory or _default_pipeline_factory

        self._processor: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._init_time_ms: float | None = None
        self._last_inference_time_ms: float | None = None
        self._last_postprocess_time_ms: float | None = None

    @property
    def model_name(self) -> str:
        """Return configured Hugging Face checkpoint identifier."""
        return self._model_name

    @property
    def device(self) -> str:
        """Return configured inference device ('cpu')."""
        return self._device

    @property
    def is_loaded(self) -> bool:
        """Return whether the processor and model are loaded."""
        return self._processor is not None and self._model is not None

    @property
    def init_time_ms(self) -> float | None:
        """Return model initialization duration in milliseconds, if loaded."""
        return self._init_time_ms

    @property
    def last_inference_time_ms(self) -> float | None:
        """Return the most recent model forward-pass duration in milliseconds."""
        return self._last_inference_time_ms

    @property
    def last_postprocess_time_ms(self) -> float | None:
        """Return the most recent depth postprocessing duration in milliseconds."""
        return self._last_postprocess_time_ms

    def load_model(self) -> None:
        """Load and cache the Depth Anything V2 Small processor and model once."""
        if self.is_loaded:
            return

        with self._load_lock:
            if self.is_loaded:
                return

            start = time.perf_counter()
            try:
                processor, model = self._pipeline_factory(
                    self._model_name, self._cache_dir
                )
                if processor is None or model is None:
                    raise RuntimeError("Pipeline factory returned None.")
                if hasattr(model, "to"):
                    model.to(self._device)
                if hasattr(model, "eval"):
                    model.eval()
                self._processor = processor
                self._model = model
            except Exception as exc:
                logger.exception("Failed to initialize Depth Anything V2 Small model")
                raise DepthEstimationError(
                    "Failed to initialize depth estimation model."
                ) from exc

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self._init_time_ms = elapsed_ms
            logger.info(
                "Depth estimation model initialized",
                extra={"init_time_ms": elapsed_ms, "device": self._device},
            )

    def estimate(self, image: np.ndarray) -> DepthEstimationResult:
        """Estimate relative depth for a BGR image array using CPU inference."""
        if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            raise DepthEstimationError("Invalid image array provided for depth estimation.")

        self.load_model()

        height, width = image.shape[:2]
        if image.ndim == 2:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        inf_start = time.perf_counter()
        try:
            try:
                inputs = self._processor(
                    images=pil_image,
                    size={"height": self._input_size, "width": self._input_size},
                    return_tensors="pt",
                )
            except TypeError:
                inputs = self._processor(images=pil_image, return_tensors="pt")

            cpu_inputs = {
                key: val.to(self._device) if hasattr(val, "to") else val
                for key, val in inputs.items()
            }
            with torch.no_grad():
                outputs = self._model(**cpu_inputs)
            predicted_depth = getattr(outputs, "predicted_depth", None)
            if predicted_depth is None:
                raise RuntimeError("Model output missing 'predicted_depth'.")
        except Exception as exc:
            logger.exception("Depth estimation inference failed")
            raise DepthEstimationError("Depth estimation inference failed.") from exc

        inf_ms = round((time.perf_counter() - inf_start) * 1000.0, 2)
        self._last_inference_time_ms = inf_ms

        post_start = time.perf_counter()
        try:
            depth_tensor = predicted_depth
            if depth_tensor.ndim == 2:
                depth_tensor = depth_tensor.unsqueeze(0).unsqueeze(0)
            elif depth_tensor.ndim == 3:
                depth_tensor = depth_tensor.unsqueeze(1)

            resized = (
                F.interpolate(
                    depth_tensor.float(),
                    size=(height, width),
                    mode="bicubic",
                    align_corners=False,
                )
                .squeeze(0)
                .squeeze(0)
            )
            raw_depth_map = resized.detach().cpu().numpy().astype(np.float32)

            normalized_map = normalize_relative_depth_map(
                raw_depth_map,
                low_percentile=self._settings.depth_norm_low_percentile,
                high_percentile=self._settings.depth_norm_high_percentile,
            )
            summary = summarize_depth_regions(
                normalized_map,
                near_threshold=self._settings.depth_near_threshold,
                middle_threshold=self._settings.depth_middle_threshold,
            )
        except DepthEstimationError:
            raise
        except Exception as exc:
            logger.exception("Depth estimation postprocessing failed")
            raise DepthEstimationError("Depth estimation postprocessing failed.") from exc

        post_ms = round((time.perf_counter() - post_start) * 1000.0, 2)
        self._last_postprocess_time_ms = post_ms

        if self._settings.depth_debug_visualization:
            # Best-effort diagnostics only: never let debug IO fail depth estimation.
            self._save_debug_visualization(normalized_map)

        logger.info(
            "Depth estimation completed",
            extra={
                "inference_time_ms": inf_ms,
                "postprocess_time_ms": post_ms,
                "width": width,
                "height": height,
                "device": self._device,
            },
        )

        return DepthEstimationResult(
            raw_depth_map=raw_depth_map,
            normalized_depth_map=normalized_map,
            width=width,
            height=height,
            minimum=round(float(np.min(normalized_map)), 4),
            maximum=round(float(np.max(normalized_map)), 4),
            summary=summary,
            inference_time_ms=inf_ms,
            postprocess_time_ms=post_ms,
        )

    def _save_debug_visualization(self, normalized_map: np.ndarray) -> None:
        """Persist a colorized debug depth map only when explicitly enabled.

        Best-effort: any failure (including ``cv2.imwrite`` returning ``False``)
        is logged and ignored, and only the newest ``_MAX_DEBUG_VISUALIZATIONS``
        files are kept so the outputs directory cannot grow without bound.
        """
        try:
            outputs_dir = _DEBUG_OUTPUT_DIR
            outputs_dir.mkdir(parents=True, exist_ok=True)
            vis_u8 = np.clip(normalized_map * 255.0, 0, 255).astype(np.uint8)
            colored = cv2.applyColorMap(vis_u8, cv2.COLORMAP_INFERNO)
            out_path = outputs_dir / f"{_DEBUG_FILE_PREFIX}{uuid.uuid4().hex[:12]}.png"
            if not cv2.imwrite(str(out_path), colored):
                logger.warning(
                    "Depth debug visualization write failed; continuing without it"
                )
                return
            _prune_debug_visualizations(outputs_dir)
        except Exception:
            logger.warning(
                "Depth debug visualization could not be saved; continuing without it",
                exc_info=True,
            )


def _prune_debug_visualizations(outputs_dir: Path) -> None:
    """Delete the oldest debug depth maps beyond ``_MAX_DEBUG_VISUALIZATIONS``."""
    files = sorted(
        outputs_dir.glob(f"{_DEBUG_FILE_PREFIX}*.png"),
        key=lambda path: path.stat().st_mtime,
    )
    for stale in files[: max(0, len(files) - _MAX_DEBUG_VISUALIZATIONS)]:
        try:
            stale.unlink()
        except OSError:
            logger.warning("Failed to prune old depth debug visualization", exc_info=True)
