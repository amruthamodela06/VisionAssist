"""Pydantic response schemas for VisionAssist API endpoints."""

from __future__ import annotations

from typing import Any, Literal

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


class DetectedObject(BaseModel):
    """Single object detected by YOLO11n."""

    label: str = Field(..., examples=["person"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.94])
    bounding_box: BoundingBox


class RecognizedText(BaseModel):
    """Single text region recognized by PaddleOCR."""

    text: str = Field(..., examples=["EXIT"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.97])
    bounding_box: BoundingBox


class AnalysisResult(BaseModel):
    """Scene analysis payload (Phase 2: object detection and OCR populated)."""

    objects: list[DetectedObject] = Field(default_factory=list)
    recognized_text: list[RecognizedText] = Field(default_factory=list)
    depth: dict[str, Any] | None = Field(default=None)
    scene_description: str | None = Field(default=None)


class ModuleExecutionStatus(BaseModel):
    """Execution status of an individual AI module."""

    status: Literal["success", "error"]
    error: str | None = Field(default=None)


class ModuleStatusSummary(BaseModel):
    """Per-module execution status breakdown for graceful degradation."""

    object_detection: ModuleExecutionStatus
    ocr: ModuleExecutionStatus


class TimingsMetadata(BaseModel):
    """Measured CPU execution timings in milliseconds."""

    object_detection_ms: float | None = Field(default=None, ge=0.0)
    ocr_ms: float | None = Field(default=None, ge=0.0)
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
