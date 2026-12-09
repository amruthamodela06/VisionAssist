"""Context fusion module placeholder (scheduled for Phase 4)."""

from __future__ import annotations

from typing import Any


class ContextFuser:
    """Placeholder interface for combining object, OCR, and depth outputs."""

    def fuse(
        self,
        objects: list[dict[str, Any]],
        recognized_text: list[dict[str, Any]],
        depth: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Associate detected objects, OCR text regions, and relative depth.

        Planned for Phase 4.
        """
        raise NotImplementedError("Context fusion will be implemented in Phase 4.")
