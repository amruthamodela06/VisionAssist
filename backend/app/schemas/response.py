"""Pydantic response schemas for VisionAssist API endpoints."""

from __future__ import annotations

from typing import Any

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


class AnalysisResult(BaseModel):
    """Scene analysis payload (placeholder structure in Phase 1)."""

    objects: list[dict[str, Any]] = Field(default_factory=list)
    recognized_text: list[dict[str, Any]] = Field(default_factory=list)
    depth: dict[str, Any] | None = Field(default=None)
    scene_description: str | None = Field(default=None)


class AnalyzeResponse(BaseModel):
    """Response schema for POST /analyze."""

    request_id: str = Field(..., examples=["a1b2c3d4e5f6"])
    status: str = Field(..., examples=["success"])
    message: str = Field(
        ...,
        examples=[
            "Image received successfully. AI processing will be added in subsequent phases."
        ],
    )
    image: ImageMetadata
    analysis: AnalysisResult


class ErrorResponse(BaseModel):
    """Standardized error response schema."""

    request_id: str | None = Field(default=None)
    status: str = Field(default="error")
    error_code: str
    message: str
