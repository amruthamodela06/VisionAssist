"""Deterministic context-fusion module (Phase 4).

Combines YOLO11n object detections, PaddleOCR recognized text regions, and
Depth Anything V2 Small relative depth estimates into a structured scene
representation for downstream Phase 5 VLM reasoning.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from typing import Any, Literal

from app.core.config import Settings
from app.core.exceptions import ContextFusionError

logger = logging.getLogger("visionassist.context_fusion")

_VALID_DEPTH_CATEGORIES = frozenset({"near", "middle", "far"})


def _parse_clamped_box(
    raw_box: Any,
    *,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int] | None:
    """Validate and clamp a bounding box dict to image bounds, or return None."""
    if not isinstance(raw_box, dict):
        return None
    try:
        x1 = int(raw_box["x1"])
        y1 = int(raw_box["y1"])
        x2 = int(raw_box["x2"])
        y2 = int(raw_box["y2"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None

    cx1 = max(0, min(x1, image_width))
    cy1 = max(0, min(y1, image_height))
    cx2 = max(0, min(x2, image_width))
    cy2 = max(0, min(y2, image_height))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return (cx1, cy1, cx2, cy2)


def _fallback_coord(raw_bbox: dict[str, Any], key: str) -> int:
    """Return a non-negative int coordinate, or 0 when missing or not int-convertible."""
    try:
        return max(0, int(raw_bbox.get(key, 0)))
    except (TypeError, ValueError, OverflowError):
        return 0


def _fallback_bbox(raw_bbox: Any) -> dict[str, int]:
    """Best-effort echo of an unusable bounding box that never raises.

    Used only when ``_parse_clamped_box`` rejects a box. Non-dict inputs (lists,
    strings, ``None``) and non-numeric coordinates degrade to ``0`` instead of
    failing the whole fusion step (issue #81 / BUG-020).
    """
    if not isinstance(raw_bbox, dict):
        return {"x1": 0, "y1": 0, "x2": 0, "y2": 0}
    return {key: _fallback_coord(raw_bbox, key) for key in ("x1", "y1", "x2", "y2")}


def _box_area(box: tuple[int, int, int, int]) -> int:
    """Return pixel area of a valid (x1, y1, x2, y2) box."""
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection_area(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> int:
    """Return intersection area in pixels between two boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _compute_image_position(
    box: tuple[int, int, int, int],
    *,
    image_width: int,
    image_height: int,
) -> dict[str, str]:
    """Derive horizontal and vertical thirds within the 2D image frame."""
    cx_norm = ((box[0] + box[2]) / 2.0) / float(image_width)
    cy_norm = ((box[1] + box[3]) / 2.0) / float(image_height)

    if cx_norm < (1.0 / 3.0):
        horizontal: Literal["left", "center", "right"] = "left"
    elif cx_norm <= (2.0 / 3.0):
        horizontal = "center"
    else:
        horizontal = "right"

    if cy_norm < (1.0 / 3.0):
        vertical: Literal["top", "middle", "bottom"] = "top"
    elif cy_norm <= (2.0 / 3.0):
        vertical = "middle"
    else:
        vertical = "bottom"

    return {"horizontal": horizontal, "vertical": vertical}


def _sanitize_relative_depth(raw_depth: Any) -> dict[str, Any] | None:
    """Preserve valid Phase 3 relative depth without inventing missing values."""
    if not isinstance(raw_depth, dict):
        return None
    raw_val = raw_depth.get("value")
    if raw_val is None:
        raw_val = raw_depth.get("score")
    category = raw_depth.get("category")

    try:
        score = float(raw_val)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        return None
    if not isinstance(category, str) or category not in _VALID_DEPTH_CATEGORIES:
        return None

    return {"score": round(score, 4), "category": category}


class ContextFusion:
    """Deterministic fusion of object detections, OCR regions, and relative depth."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        ocr_containment_threshold: float | None = None,
        ocr_iou_threshold: float | None = None,
        spatial_gap_ratio: float | None = None,
        depth_diff_threshold: float | None = None,
    ) -> None:
        active_settings = settings or Settings()
        self._ocr_containment_threshold = (
            ocr_containment_threshold
            if ocr_containment_threshold is not None
            else active_settings.fusion_ocr_containment_threshold
        )
        self._ocr_iou_threshold = (
            ocr_iou_threshold
            if ocr_iou_threshold is not None
            else active_settings.fusion_ocr_iou_threshold
        )
        self._spatial_gap_ratio = (
            spatial_gap_ratio
            if spatial_gap_ratio is not None
            else active_settings.fusion_spatial_gap_ratio
        )
        self._depth_diff_threshold = (
            depth_diff_threshold
            if depth_diff_threshold is not None
            else active_settings.fusion_depth_diff_threshold
        )
        self._last_fusion_time_ms: float | None = None

    @property
    def last_fusion_time_ms(self) -> float | None:
        """Return the most recent context-fusion duration in milliseconds."""
        return self._last_fusion_time_ms

    def fuse(
        self,
        *,
        objects: list[dict[str, Any]],
        recognized_text: list[dict[str, Any]],
        depth: dict[str, Any] | None,
        image_width: int,
        image_height: int,
    ) -> dict[str, Any]:
        """Combine detections, OCR, and relative depth into structured scene context."""
        if image_width <= 0 or image_height <= 0:
            raise ContextFusionError(
                "Invalid image dimensions provided for context fusion."
            )

        start = time.perf_counter()
        try:
            fused_objects, valid_boxes = self._build_fused_objects(
                objects=objects,
                image_width=image_width,
                image_height=image_height,
            )
            fused_text = self._associate_ocr_to_objects(
                recognized_text=recognized_text,
                fused_objects=fused_objects,
                valid_boxes=valid_boxes,
                image_width=image_width,
                image_height=image_height,
            )
            relationships = self._build_spatial_relationships(
                fused_objects=fused_objects,
                valid_boxes=valid_boxes,
                image_width=image_width,
                image_height=image_height,
            )
            scene_facts = self._build_scene_facts(
                fused_objects=fused_objects,
                fused_text=fused_text,
                depth=depth,
            )
        except ContextFusionError:
            raise
        except Exception as exc:
            logger.exception("Deterministic context fusion failed")
            raise ContextFusionError("Context fusion failed during processing.") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self._last_fusion_time_ms = elapsed_ms

        return {
            "status": "success",
            "objects": fused_objects,
            "recognized_text": fused_text,
            "relationships": relationships,
            "scene_facts": scene_facts,
        }

    def _build_fused_objects(
        self,
        *,
        objects: list[dict[str, Any]],
        image_width: int,
        image_height: int,
    ) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int, int, int]]]:
        """Normalize detected objects with image-frame positions and depth context."""
        fused_objects: list[dict[str, Any]] = []
        valid_boxes: dict[str, tuple[int, int, int, int]] = {}

        for idx, obj in enumerate(objects, start=1):
            object_id = f"object_{idx}"
            raw_bbox = obj.get("bounding_box") or {}
            clamped_box = _parse_clamped_box(
                raw_bbox,
                image_width=image_width,
                image_height=image_height,
            )

            if clamped_box is not None:
                valid_boxes[object_id] = clamped_box
                position = _compute_image_position(
                    clamped_box,
                    image_width=image_width,
                    image_height=image_height,
                )
                bbox_out = {
                    "x1": clamped_box[0],
                    "y1": clamped_box[1],
                    "x2": clamped_box[2],
                    "y2": clamped_box[3],
                }
            else:
                position = None
                bbox_out = _fallback_bbox(raw_bbox)

            fused_objects.append(
                {
                    "object_id": object_id,
                    "label": str(obj.get("label", "unknown")),
                    "confidence": round(float(obj.get("confidence", 0.0)), 4),
                    "bounding_box": bbox_out,
                    "image_position": position,
                    "relative_depth": _sanitize_relative_depth(obj.get("relative_depth")),
                    "associated_text": [],
                }
            )

        return fused_objects, valid_boxes

    def _associate_ocr_to_objects(
        self,
        *,
        recognized_text: list[dict[str, Any]],
        fused_objects: list[dict[str, Any]],
        valid_boxes: dict[str, tuple[int, int, int, int]],
        image_width: int,
        image_height: int,
    ) -> list[dict[str, Any]]:
        """Associate each OCR item with at most one object when geometry supports it."""
        objects_by_id = {obj["object_id"]: obj for obj in fused_objects}
        fused_text: list[dict[str, Any]] = []

        for item in recognized_text:
            text_str = str(item.get("text", "")).strip()
            if not text_str:
                continue

            confidence = round(float(item.get("confidence", 0.0)), 4)
            raw_bbox = item.get("bounding_box") or {}
            ocr_box = _parse_clamped_box(
                raw_bbox,
                image_width=image_width,
                image_height=image_height,
            )

            if ocr_box is not None:
                bbox_out = {
                    "x1": ocr_box[0],
                    "y1": ocr_box[1],
                    "x2": ocr_box[2],
                    "y2": ocr_box[3],
                }
            else:
                bbox_out = _fallback_bbox(raw_bbox)

            best_match: tuple[int, float, int, str, str] | None = None
            if ocr_box is not None:
                ocr_area = _box_area(ocr_box)
                for obj in fused_objects:
                    obj_id = obj["object_id"]
                    obj_box = valid_boxes.get(obj_id)
                    if obj_box is None:
                        continue

                    inter = _intersection_area(ocr_box, obj_box)
                    if inter <= 0:
                        continue

                    obj_area = _box_area(obj_box)
                    containment = inter / float(ocr_area)
                    union = ocr_area + obj_area - inter
                    iou = inter / float(union) if union > 0 else 0.0

                    if containment >= self._ocr_containment_threshold:
                        candidate = (2, round(containment, 4), -obj_area, obj_id, "containment")
                    elif iou >= self._ocr_iou_threshold:
                        candidate = (1, round(iou, 4), -obj_area, obj_id, "overlap")
                    else:
                        continue

                    if best_match is None or candidate[:3] > best_match[:3]:
                        best_match = candidate

            if best_match is not None:
                _, assoc_conf, _, matched_id, method = best_match
                objects_by_id[matched_id]["associated_text"].append(
                    {
                        "text": text_str,
                        "confidence": confidence,
                        "bounding_box": bbox_out,
                        "association_method": method,
                        "association_confidence": assoc_conf,
                    }
                )
                fused_text.append(
                    {
                        "text": text_str,
                        "confidence": confidence,
                        "bounding_box": bbox_out,
                        "associated_object_id": matched_id,
                        "association_method": method,
                        "association_confidence": assoc_conf,
                    }
                )
            else:
                fused_text.append(
                    {
                        "text": text_str,
                        "confidence": confidence,
                        "bounding_box": bbox_out,
                        "associated_object_id": None,
                        "association_method": None,
                        "association_confidence": None,
                    }
                )

        return fused_text

    def _build_spatial_relationships(
        self,
        *,
        fused_objects: list[dict[str, Any]],
        valid_boxes: dict[str, tuple[int, int, int, int]],
        image_width: int,
        image_height: int,
    ) -> list[dict[str, Any]]:
        """Generate canonical, non-redundant pairwise geometric and depth relations."""
        relationships: list[dict[str, Any]] = []
        n = len(fused_objects)

        for i in range(n):
            obj_i = fused_objects[i]
            id_i = obj_i["object_id"]
            box_i = valid_boxes.get(id_i)
            if box_i is None:
                continue

            cx_i = ((box_i[0] + box_i[2]) / 2.0) / float(image_width)
            cy_i = ((box_i[1] + box_i[3]) / 2.0) / float(image_height)
            area_i = _box_area(box_i)
            depth_i = obj_i["relative_depth"]

            for j in range(i + 1, n):
                obj_j = fused_objects[j]
                id_j = obj_j["object_id"]
                box_j = valid_boxes.get(id_j)
                if box_j is None:
                    continue

                inter = _intersection_area(box_i, box_j)
                if inter > 0:
                    area_j = _box_area(box_j)
                    union = area_i + area_j - inter
                    iou = round(inter / float(union), 4) if union > 0 else 0.0
                    relationships.append(
                        {
                            "subject_id": id_i,
                            "relation": "overlapping",
                            "object_id": id_j,
                            "evidence": {"iou": iou},
                        }
                    )

                cx_j = ((box_j[0] + box_j[2]) / 2.0) / float(image_width)
                dx = cx_j - cx_i
                if abs(dx) >= self._spatial_gap_ratio:
                    left_id, right_id = (id_i, id_j) if dx > 0 else (id_j, id_i)
                    relationships.append(
                        {
                            "subject_id": left_id,
                            "relation": "left_of",
                            "object_id": right_id,
                            "evidence": {"horizontal_center_delta": round(abs(dx), 4)},
                        }
                    )

                cy_j = ((box_j[1] + box_j[3]) / 2.0) / float(image_height)
                dy = cy_j - cy_i
                if abs(dy) >= self._spatial_gap_ratio:
                    top_id, bottom_id = (id_i, id_j) if dy > 0 else (id_j, id_i)
                    relationships.append(
                        {
                            "subject_id": top_id,
                            "relation": "above",
                            "object_id": bottom_id,
                            "evidence": {"vertical_center_delta": round(abs(dy), 4)},
                        }
                    )

                depth_j = obj_j["relative_depth"]
                if depth_i is not None and depth_j is not None:
                    diff = depth_i["score"] - depth_j["score"]
                    if abs(diff) >= self._depth_diff_threshold:
                        near_id, far_id = (id_i, id_j) if diff > 0 else (id_j, id_i)
                        relationships.append(
                            {
                                "subject_id": near_id,
                                "relation": "closer_than",
                                "object_id": far_id,
                                "evidence": {
                                    "relative_depth_delta": round(abs(diff), 4)
                                },
                            }
                        )

        return relationships

    def _build_scene_facts(
        self,
        *,
        fused_objects: list[dict[str, Any]],
        fused_text: list[dict[str, Any]],
        depth: dict[str, Any] | None,
    ) -> list[str]:
        """Generate concise, strictly evidence-grounded factual scene statements."""
        if not fused_objects and not fused_text:
            facts = ["No objects or text were detected."]
        else:
            facts = []

        label_counts = Counter(obj["label"] for obj in fused_objects)
        for label, count in sorted(label_counts.items()):
            noun = "detection is" if count == 1 else "detections are"
            facts.append(f"{count} {label} {noun} present.")

        for obj in fused_objects:
            obj_id = obj["object_id"]
            label = obj["label"]
            pos = obj["image_position"]
            if pos is not None:
                facts.append(
                    f"{obj_id} ({label}) is located in the {pos['vertical']} "
                    f"{pos['horizontal']} of the image frame."
                )
            rel_depth = obj["relative_depth"]
            if rel_depth is not None:
                facts.append(
                    f"{obj_id} ({label}) has a relative depth category of "
                    f"{rel_depth['category']} (score {rel_depth['score']})."
                )

        obj_labels = {obj["object_id"]: obj["label"] for obj in fused_objects}
        for item in fused_text:
            text_val = item["text"]
            matched_id = item["associated_object_id"]
            if matched_id is not None:
                label = obj_labels.get(matched_id, "object")
                facts.append(
                    f"Recognized text '{text_val}' is associated with "
                    f"{matched_id} ({label}) via {item['association_method']}."
                )
            else:
                facts.append(
                    f"Recognized text '{text_val}' is present but is not "
                    "confidently associated with any detected object."
                )

        if isinstance(depth, dict) and depth.get("status") == "success":
            summary = depth.get("summary") or {}
            near_pct = round(float(summary.get("near_region_ratio", 0.0)) * 100.0, 1)
            mid_pct = round(float(summary.get("middle_region_ratio", 0.0)) * 100.0, 1)
            far_pct = round(float(summary.get("far_region_ratio", 0.0)) * 100.0, 1)
            facts.append(
                f"Relative depth summary: {near_pct}% near, {mid_pct}% middle, {far_pct}% far."
            )
        else:
            facts.append("Relative depth information is unavailable.")

        return facts


ContextFuser = ContextFusion
