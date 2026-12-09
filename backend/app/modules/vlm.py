"""Vision-Language Model client placeholder (scheduled for Phase 5)."""

from __future__ import annotations

from typing import Any


class SceneDescriber:
    """Placeholder interface for hosted VLM scene description generation."""

    def describe(
        self,
        image_bytes: bytes,
        scene_context: dict[str, Any],
    ) -> str:
        """Generate a concise, grounded scene description from image and fused context.

        Planned for Phase 5.
        """
        raise NotImplementedError("VLM integration will be implemented in Phase 5.")
