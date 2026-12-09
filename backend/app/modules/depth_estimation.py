"""Monocular depth estimation placeholder (scheduled for Phase 3: Depth Anything V2 Small)."""

from __future__ import annotations

from typing import Any

import numpy as np


class DepthEstimator:
    """Placeholder interface for relative monocular depth estimation."""

    def estimate(self, image: np.ndarray) -> dict[str, Any]:
        """Estimate relative depth map and summaries from an image array.

        Planned for Phase 3 using Depth Anything V2 Small on CPU.
        """
        raise NotImplementedError("Depth estimation will be implemented in Phase 3.")
