"""OCR module placeholder (scheduled for Phase 2: PaddleOCR)."""

from __future__ import annotations

from typing import Any

import numpy as np


class TextRecognizer:
    """Placeholder interface for extracting visible text from images."""

    def recognize(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Extract recognized text regions from an image array.

        Planned for Phase 2 using PaddleOCR.
        """
        raise NotImplementedError("OCR will be implemented in Phase 2.")
