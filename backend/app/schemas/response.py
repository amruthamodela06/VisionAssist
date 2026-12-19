"""Pydantic response schemas for VisionAssist API endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: str = Field(..., examples=["healthy"])
    service: str = Field(..., examples=["VisionAssist Backend"])
    version: str = Field(..., examples=["0.1.0"])


class ImageMetadata(BaseModel):
    """Validated metadata extracted from the decoded image."""

    format: str = Field(..., examples=["JPEG"])
    width: int = Field(..., ge=1, examples=[1280])
    height: int = Field(..., ge=1, examples=[720])


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box relative to the original uploaded image."""

    x1: int = Field(..., ge=0, examples=[100])
    y1: int = Field(..., ge=0, examples=[120])
    x2: int = Field(..., ge=0, examples=[250])
    y2: int = Field(..., ge=0, examples=[300])


class RelativeDepthEstimate(BaseModel):
    """Normalized relative depth estimate for a detected object (not physical metres)."""

    value: float = Field(..., ge=0.0, le=1.0, examples=[0.72])
    category: Literal["near", "middle", "far"] = Field(..., examples=["near"])


class DetectedObject(BaseModel):
    """Single object detected by YOLO11n with optional Phase 3 relative depth."""

    label: str = Field(..., examples=["person"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.94])
    bounding_box: BoundingBox
    relative_depth: RelativeDepthEstimate | None = Field(default=None)


class RecognizedText(BaseModel):
    """Single text region recognized by PaddleOCR."""

    text: str = Field(..., examples=["EXIT"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.97])
    bounding_box: BoundingBox


class RelativeDepthRange(BaseModel):
    """Normalized relative depth range for the image."""

    minimum: float = Field(..., ge=0.0, le=1.0, examples=[0.0])
    maximum: float = Field(..., ge=0.0, le=1.0, examples=[1.0])


class DepthRegionSummary(BaseModel):
    """Distribution of near, middle, and far pixels across the normalized depth map."""

    near_region_ratio: float = Field(..., ge=0.0, le=1.0, examples=[0.25])
    middle_region_ratio: float = Field(..., ge=0.0, le=1.0, examples=[0.4])
    far_region_ratio: float = Field(..., ge=0.0, le=1.0, examples=[0.35])


class DepthAnalysis(BaseModel):
    """Compact depth metadata returned in API responses (raw array omitted)."""

    status: Literal["success", "error"]
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    relative_depth_range: RelativeDepthRange
    summary: DepthRegionSummary


class ImagePosition(BaseModel):
    """Object position within the 2D image frame (not physical user-relative direction)."""

    horizontal: Literal["left", "center", "right"]
    vertical: Literal["top", "middle", "bottom"]


class FusedRelativeDepth(BaseModel):
    """Relative depth score and category preserved for context fusion."""

    score: float = Field(..., ge=0.0, le=1.0)
    category: Literal["near", "middle", "far"]


class AssociatedTextItem(BaseModel):
    """OCR text region geometrically associated with a detected object."""

    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bounding_box: BoundingBox
    association_method: Literal["containment", "overlap"]
    association_confidence: float = Field(..., ge=0.0, le=1.0)


class FusedObject(BaseModel):
    """Structured object representation combining detection, position, depth, and OCR."""

    object_id: str
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bounding_box: BoundingBox
    image_position: ImagePosition | None = Field(default=None)
    relative_depth: FusedRelativeDepth | None = Field(default=None)
    associated_text: list[AssociatedTextItem] = Field(default_factory=list)


class FusedRecognizedText(BaseModel):
    """OCR text region with optional geometric association to an object."""

    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bounding_box: BoundingBox
    associated_object_id: str | None = Field(default=None)
    association_method: Literal["containment", "overlap"] | None = Field(default=None)
    association_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class SpatialRelationship(BaseModel):
    """Deterministic geometric or relative-depth relationship between two objects."""

    subject_id: str
    relation: Literal["left_of", "above", "overlapping", "closer_than"]
    object_id: str
    evidence: dict[str, float] = Field(default_factory=dict)


class ContextFusionResult(BaseModel):
    """Structured scene context produced by Phase 4 deterministic fusion."""

    status: Literal["success", "error"]
    objects: list[FusedObject] = Field(default_factory=list)
    recognized_text: list[FusedRecognizedText] = Field(default_factory=list)
    relationships: list[SpatialRelationship] = Field(default_factory=list)
    scene_facts: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """Scene analysis payload (Phase 4: includes structured context fusion)."""

    objects: list[DetectedObject] = Field(default_factory=list)
    recognized_text: list[RecognizedText] = Field(default_factory=list)
    depth: DepthAnalysis | None = Field(default=None)
    context: ContextFusionResult | None = Field(default=None)
    scene_description: str | None = Field(default=None)


class ModuleExecutionStatus(BaseModel):
    """Execution status of an individual AI module."""

    status: Literal["success", "disabled", "error"]
    error: str | None = Field(default=None)


class ModuleStatusSummary(BaseModel):
    """Per-module execution status breakdown for graceful degradation."""

    object_detection: ModuleExecutionStatus
    ocr: ModuleExecutionStatus
    depth_estimation: ModuleExecutionStatus
    context_fusion: ModuleExecutionStatus
    vlm: ModuleExecutionStatus


class TimingsMetadata(BaseModel):
    """Measured CPU execution timings in milliseconds."""

    object_detection_ms: float | None = Field(default=None, ge=0.0)
    ocr_ms: float | None = Field(default=None, ge=0.0)
    depth_estimation_ms: float | None = Field(default=None, ge=0.0)
    depth_postprocess_ms: float | None = Field(default=None, ge=0.0)
    object_depth_association_ms: float | None = Field(default=None, ge=0.0)
    context_fusion_ms: float | None = Field(default=None, ge=0.0)
    vlm_ms: float | None = Field(default=None, ge=0.0)
    total_analysis_ms: float = Field(..., ge=0.0)


class AnalyzeResponse(BaseModel):
    """Response schema for POST /analyze."""

    request_id: str = Field(..., examples=["a1b2c3d4e5f6"])
    status: Literal["success", "partial_success", "error"] = Field(
        ..., examples=["success"]
    )
    message: str = Field(..., examples=["Image analyzed successfully."])
    image: ImageMetadata
    analysis: AnalysisResult
    module_status: ModuleStatusSummary
    timings_ms: TimingsMetadata


class ErrorResponse(BaseModel):
    """Standardized error response schema."""

    request_id: str | None = Field(default=None)
    status: str = Field(default="error")
    error_code: str
    message: str


class AuthSessionRequest(BaseModel):
    """Request body for establishing a short-lived Bearer session."""

    pairing_credential: str = Field(..., min_length=1, max_length=512, repr=False)
    device_id: str | None = Field(default=None, max_length=64)


class AuthSessionResponse(BaseModel):
    """Short-lived Bearer token issued for authorized analysis requests."""

    access_token: str = Field(..., repr=False)
    token_type: Literal["bearer"] = Field(default="bearer")
    expires_in: int = Field(..., ge=1)
