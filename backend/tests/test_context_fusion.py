"""Unit tests for deterministic Phase 4 ContextFusion (offline, synthetic)."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.config import Settings
from app.core.exceptions import ContextFusionError
from app.modules.context_fusion import ContextFusion
from app.modules.depth_estimation import DepthEstimator
from app.modules.object_detection import ObjectDetector
from app.modules.ocr import TextRecognizer
from app.services.analysis_service import AnalysisService


def _depth_summary() -> dict[str, Any]:
    return {
        "status": "success",
        "width": 900,
        "height": 900,
        "relative_depth_range": {"minimum": 0.0, "maximum": 1.0},
        "summary": {
            "near_region_ratio": 0.25,
            "middle_region_ratio": 0.45,
            "far_region_ratio": 0.3,
        },
    }


def test_fusion_empty_inputs() -> None:
    """Verify empty objects and OCR inputs produce valid empty scene context."""
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[],
        recognized_text=[],
        depth=_depth_summary(),
        image_width=640,
        image_height=480,
    )

    assert result["status"] == "success"
    assert result["objects"] == []
    assert result["recognized_text"] == []
    assert result["relationships"] == []
    assert "No objects or text were detected." in result["scene_facts"]


def test_fusion_single_object_positioning_and_depth() -> None:
    """Verify single object positioning and relative depth preservation."""
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[
            {
                "label": "bus",
                "confidence": 0.94,
                "bounding_box": {"x1": 300, "y1": 300, "x2": 600, "y2": 600},
                "relative_depth": {"value": 0.52, "category": "middle"},
            }
        ],
        recognized_text=[],
        depth=_depth_summary(),
        image_width=900,
        image_height=900,
    )

    obj = result["objects"][0]
    assert obj["object_id"] == "object_1"
    assert obj["image_position"] == {"horizontal": "center", "vertical": "middle"}
    assert obj["relative_depth"] == {"score": 0.52, "category": "middle"}
    assert obj["associated_text"] == []


def test_fusion_horizontal_and_vertical_grid_positions() -> None:
    """Verify all horizontal (left/center/right) and vertical (top/middle/bottom) zones."""
    fusion = ContextFusion()
    objects = [
        {"label": "a", "confidence": 0.9, "bounding_box": {"x1": 10, "y1": 10, "x2": 100, "y2": 100}},
        {"label": "b", "confidence": 0.9, "bounding_box": {"x1": 400, "y1": 400, "x2": 500, "y2": 500}},
        {"label": "c", "confidence": 0.9, "bounding_box": {"x1": 750, "y1": 750, "x2": 850, "y2": 850}},
    ]
    result = fusion.fuse(
        objects=objects,
        recognized_text=[],
        depth=None,
        image_width=900,
        image_height=900,
    )

    positions = [obj["image_position"] for obj in result["objects"]]
    assert positions == [
        {"horizontal": "left", "vertical": "top"},
        {"horizontal": "center", "vertical": "middle"},
        {"horizontal": "right", "vertical": "bottom"},
    ]


def test_fusion_missing_and_invalid_depth_not_fabricated() -> None:
    """Verify missing or invalid relative depth stays None without invention."""
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[
            {
                "label": "person",
                "confidence": 0.9,
                "bounding_box": {"x1": 10, "y1": 10, "x2": 100, "y2": 200},
                "relative_depth": None,
            },
            {
                "label": "chair",
                "confidence": 0.8,
                "bounding_box": {"x1": 200, "y1": 10, "x2": 300, "y2": 200},
                "relative_depth": {"value": float("nan"), "category": "near"},
            },
        ],
        recognized_text=[],
        depth=None,
        image_width=600,
        image_height=400,
    )

    assert result["objects"][0]["relative_depth"] is None
    assert result["objects"][1]["relative_depth"] is None
    assert "Relative depth information is unavailable." in result["scene_facts"]


def test_fusion_invalid_bounding_boxes_and_dimensions() -> None:
    """Verify invalid object/OCR boxes are handled safely and invalid image dims raise."""
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[
            {
                "label": "broken",
                "confidence": 0.5,
                "bounding_box": {"x1": 500, "y1": 500, "x2": 400, "y2": 400},
                "relative_depth": None,
            }
        ],
        recognized_text=[
            {
                "text": "SIGN",
                "confidence": 0.9,
                "bounding_box": {"x1": 100, "y1": 100, "x2": 100, "y2": 120},
            }
        ],
        depth=None,
        image_width=640,
        image_height=480,
    )

    assert result["objects"][0]["image_position"] is None
    assert result["recognized_text"][0]["associated_object_id"] is None

    with pytest.raises(ContextFusionError):
        fusion.fuse(
            objects=[],
            recognized_text=[],
            depth=None,
            image_width=0,
            image_height=480,
        )


def test_fusion_ocr_containment_overlap_and_nearby_rejection() -> None:
    """Verify OCR containment, overlap, unassociated nearby text, and single-object assignment."""
    fusion = ContextFusion(
        ocr_containment_threshold=0.5,
        ocr_iou_threshold=0.15,
    )
    objects = [
        {
            "label": "stop sign",
            "confidence": 0.95,
            "bounding_box": {"x1": 100, "y1": 100, "x2": 220, "y2": 220},
        },
        {
            "label": "bus",
            "confidence": 0.92,
            "bounding_box": {"x1": 300, "y1": 100, "x2": 700, "y2": 500},
        },
    ]
    recognized_text = [
        # Contained inside stop sign (object_1)
        {
            "text": "STOP",
            "confidence": 0.99,
            "bounding_box": {"x1": 120, "y1": 140, "x2": 200, "y2": 180},
        },
        # Significant overlap with stop sign (not 50% contained, but IoU >= 0.15)
        {
            "text": "ONE WAY",
            "confidence": 0.91,
            "bounding_box": {"x1": 80, "y1": 190, "x2": 230, "y2": 250},
        },
        # Near bus (20px away) with zero overlap -> must NOT associate with bus
        {
            "text": "DOWNTOWN",
            "confidence": 0.94,
            "bounding_box": {"x1": 320, "y1": 40, "x2": 500, "y2": 80},
        },
    ]

    result = fusion.fuse(
        objects=objects,
        recognized_text=recognized_text,
        depth=None,
        image_width=900,
        image_height=600,
    )

    txt_by_name = {item["text"]: item for item in result["recognized_text"]}
    assert txt_by_name["STOP"]["associated_object_id"] == "object_1"
    assert txt_by_name["STOP"]["association_method"] == "containment"
    assert txt_by_name["ONE WAY"]["associated_object_id"] == "object_1"
    assert txt_by_name["ONE WAY"]["association_method"] == "overlap"
    assert txt_by_name["DOWNTOWN"]["associated_object_id"] is None
    assert txt_by_name["DOWNTOWN"]["association_method"] is None

    # Bus has no associated text; stop sign has both texts
    assert len(result["objects"][0]["associated_text"]) == 2
    assert result["objects"][1]["associated_text"] == []


def test_fusion_spatial_relationships_non_redundant_and_grounded() -> None:
    """Verify left_of, above, overlapping, and closer_than relationships with evidence."""
    fusion = ContextFusion(spatial_gap_ratio=0.05, depth_diff_threshold=0.1)
    objects = [
        {
            "label": "person",
            "confidence": 0.9,
            "bounding_box": {"x1": 50, "y1": 50, "x2": 250, "y2": 300},
            "relative_depth": {"value": 0.8, "category": "near"},
        },
        {
            "label": "bus",
            "confidence": 0.93,
            "bounding_box": {"x1": 200, "y1": 250, "x2": 700, "y2": 650},
            "relative_depth": {"value": 0.35, "category": "middle"},
        },
    ]

    result = fusion.fuse(
        objects=objects,
        recognized_text=[],
        depth=_depth_summary(),
        image_width=900,
        image_height=900,
    )

    rels = {(r["subject_id"], r["relation"], r["object_id"]): r["evidence"] for r in result["relationships"]}
    assert ("object_1", "overlapping", "object_2") in rels
    assert ("object_1", "left_of", "object_2") in rels
    assert ("object_1", "above", "object_2") in rels
    assert ("object_1", "closer_than", "object_2") in rels
    # Ensure no contradictory reverse relationships
    assert ("object_2", "left_of", "object_1") not in rels
    assert ("object_2", "closer_than", "object_1") not in rels


def test_fusion_deterministic_and_no_fabricated_semantics() -> None:
    """Verify repeated runs are identical and contain no unsupported semantic claims."""
    fusion = ContextFusion()
    kwargs = {
        "objects": [
            {
                "label": "person",
                "confidence": 0.9,
                "bounding_box": {"x1": 40, "y1": 200, "x2": 180, "y2": 500},
                "relative_depth": {"value": 0.7, "category": "near"},
            },
            {
                "label": "bus",
                "confidence": 0.95,
                "bounding_box": {"x1": 220, "y1": 150, "x2": 750, "y2": 520},
                "relative_depth": {"value": 0.4, "category": "middle"},
            },
        ],
        "recognized_text": [
            {
                "text": "EMT",
                "confidence": 0.99,
                "bounding_box": {"x1": 400, "y1": 220, "x2": 450, "y2": 250},
            }
        ],
        "depth": _depth_summary(),
        "image_width": 810,
        "image_height": 1080,
    }

    run1 = fusion.fuse(**kwargs)
    run2 = fusion.fuse(**kwargs)
    assert run1 == run2

    joined_facts = " ".join(run1["scene_facts"]).lower()
    for forbidden in ("boarding", "waiting", "meters", "metres", "feet", "safe to"):
        assert forbidden not in joined_facts


def test_service_handles_context_fusion_failure_gracefully() -> None:
    """Verify AnalysisService preserves upstream results when context fusion fails."""
    import io
    from PIL import Image

    class _FakeYOLO:
        def predict(self, **kwargs: Any) -> list[Any]:
            return []

    class _FakeOCR:
        def predict(self, image: Any) -> list[dict[str, Any]]:
            return [{"rec_texts": ["EXIT"], "rec_scores": [0.98], "rec_boxes": [[10, 10, 80, 40]]}]

    class _CrashingFusion(ContextFusion):
        def fuse(self, **kwargs: Any) -> dict[str, Any]:
            raise ContextFusionError(r"C:\secret\fusion_crash")

    buf = io.BytesIO()
    Image.new("RGB", (200, 150), color=(10, 20, 30)).save(buf, format="PNG")

    service = AnalysisService(
        settings=Settings(),
        object_detector=ObjectDetector(model_factory=lambda _: _FakeYOLO()),
        text_recognizer=TextRecognizer(engine_factory=lambda **_: _FakeOCR()),
        depth_estimator=DepthEstimator(
            pipeline_factory=lambda *_: (
                lambda images, **kw: {"pixel_values": __import__("torch").zeros((1, 3, 16, 16))},
                type(
                    "_M",
                    (),
                    {
                        "to": lambda s, d: s,
                        "eval": lambda s: s,
                        "__call__": lambda s, **kw: type(
                            "_O",
                            (),
                            {"predicted_depth": __import__("torch").ones((1, 16, 16))},
                        )(),
                    },
                )(),
            )
        ),
        context_fusion=_CrashingFusion(),
    )

    response = service.analyze_image(buf.getvalue(), "image/png", request_id="req-fusion-fail")
    assert response.status == "partial_success"
    assert response.analysis.context is None
    assert len(response.analysis.recognized_text) == 1
    assert response.analysis.depth is not None
    assert response.module_status.context_fusion.status == "error"
    assert response.module_status.context_fusion.error is not None
    assert "C:\\secret" not in response.module_status.context_fusion.error


# --- BUG-020 (#81): non-dict / malformed bounding boxes degrade safely ---------


@pytest.mark.parametrize(
    "bad_bbox",
    [
        [10, 20, 30, 40],
        "10,20,30,40",
        12345,
        (1, 2, 3, 4),
        {"x1": "left", "y1": None, "x2": [1], "y2": float("nan")},
        {"x1": float("inf"), "y1": 5, "x2": 2, "y2": 1},
    ],
    ids=["list", "string", "int", "tuple", "non_numeric_values", "inf_value"],
)
def test_fusion_survives_malformed_bounding_boxes(bad_bbox: Any) -> None:
    """fuse() must not raise on non-dict or non-numeric object/OCR bounding boxes."""
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[{"label": "thing", "confidence": 0.8, "bounding_box": bad_bbox}],
        recognized_text=[{"text": "SIGN", "confidence": 0.9, "bounding_box": bad_bbox}],
        depth=None,
        image_width=640,
        image_height=480,
    )

    obj = result["objects"][0]
    text = result["recognized_text"][0]
    assert result["status"] == "success"
    assert obj["image_position"] is None
    assert text["associated_object_id"] is None
    for bbox in (obj["bounding_box"], text["bounding_box"]):
        assert set(bbox) == {"x1", "y1", "x2", "y2"}
        assert all(isinstance(v, int) and v >= 0 for v in bbox.values())


def test_fusion_non_dict_bbox_falls_back_to_zero_box() -> None:
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[{"label": "thing", "confidence": 0.8, "bounding_box": [10, 20, 30, 40]}],
        recognized_text=[],
        depth=None,
        image_width=640,
        image_height=480,
    )
    assert result["objects"][0]["bounding_box"] == {"x1": 0, "y1": 0, "x2": 0, "y2": 0}


def test_fusion_invalid_dict_bbox_fallback_is_unchanged() -> None:
    """Existing fallback output for a numeric-but-invalid dict box stays identical."""
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[
            {
                "label": "broken",
                "confidence": 0.5,
                "bounding_box": {"x1": 500, "y1": -5, "x2": 400, "y2": 400},
            }
        ],
        recognized_text=[],
        depth=None,
        image_width=640,
        image_height=480,
    )
    assert result["objects"][0]["bounding_box"] == {"x1": 500, "y1": 0, "x2": 400, "y2": 400}


def test_fusion_valid_boxes_still_fuse_alongside_malformed_ones() -> None:
    fusion = ContextFusion()
    result = fusion.fuse(
        objects=[
            {"label": "bad", "confidence": 0.5, "bounding_box": "oops"},
            {
                "label": "door",
                "confidence": 0.9,
                "bounding_box": {"x1": 100, "y1": 100, "x2": 300, "y2": 400},
            },
        ],
        recognized_text=[
            {
                "text": "EXIT",
                "confidence": 0.95,
                "bounding_box": {"x1": 150, "y1": 150, "x2": 250, "y2": 200},
            }
        ],
        depth=None,
        image_width=640,
        image_height=480,
    )
    assert result["objects"][1]["image_position"] is not None
    assert result["recognized_text"][0]["associated_object_id"] == "object_2"
