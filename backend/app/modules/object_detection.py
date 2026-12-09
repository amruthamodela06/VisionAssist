"""Object detection module placeholder (scheduled for Phase 2: Ultralytics YOLO11n)."""

from __future__ import annotations

from typing import Any

import numpy as np


class ObjectDetector:
    """Placeholder interface for local object and obstacle detection."""

    def detect(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Detect objects in an RGB/BGR image array.

        Planned for Phase 2 using Ultralytics YOLO11n on CPU.
        """
        raise NotImplementedError("Object detection will be implemented in Phase 2.")
