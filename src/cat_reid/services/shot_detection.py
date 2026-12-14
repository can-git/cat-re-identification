"""Hard-cut detection from colour histogram correlation."""

from __future__ import annotations

import cv2
import numpy as np

from cat_reid.models.types import ImageArray

HUE_BINS = 32
SATURATION_BINS = 32
HUE_RANGE = (0, 180)
SATURATION_RANGE = (0, 256)


def _histogram(frame: ImageArray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1], None, [HUE_BINS, SATURATION_BINS], [*HUE_RANGE, *SATURATION_RANGE]
    )
    return cv2.normalize(hist, hist).flatten()


class ShotBoundaryDetector:
    """Counts shots. A new shot starts when consecutive frames stop correlating.

    Tracks are cut at shot boundaries so that a single tracklet never spans
    two camera angles. See docs/design-decisions.md, DR-0002.
    """

    def __init__(self, correlation_threshold: float) -> None:
        self._threshold = correlation_threshold
        self._previous: np.ndarray | None = None
        self.shot_index = 0

    def update(self, frame: ImageArray) -> bool:
        """Advance to ``frame``. Return True when it opens a new shot."""
        current = _histogram(frame)
        previous, self._previous = self._previous, current
        if previous is None:
            return False
        correlation = cv2.compareHist(previous, current, cv2.HISTCMP_CORREL)
        if correlation >= self._threshold:
            return False
        self.shot_index += 1
        return True
