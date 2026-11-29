"""Smoothing of the gaze point and a stable choice of the attended object."""
import math

from gaze.detection import Detection


class EmaSmoother:
    """Exponential moving average of a 2D point; holds the last point through short gaps."""

    def __init__(self, alpha: float = 0.3, hold_frames: int = 10):
        self.alpha = alpha
        self.hold_frames = hold_frames
        self._point: tuple[float, float] | None = None
        self._missed = 0

    def update(self, point: tuple[float, float] | None) -> tuple[float, float] | None:
        if point is not None and not all(math.isfinite(v) for v in point):
            point = None  # NaN/inf would poison the average forever
        if point is None:
            self._missed += 1
            if self._missed > self.hold_frames:
                self._point = None
            return self._point
        self._missed = 0
        if self._point is None:
            self._point = point
        else:
            px, py = self._point
            self._point = (px + self.alpha * (point[0] - px), py + self.alpha * (point[1] - py))
        return self._point


class AttentionTracker:
    """Keeps the current target stable.

    A different candidate must appear `min_frames` times in a row before it replaces the
    target (no switching on flicker). A missing candidate (blink, no face) keeps the target
    for up to `hold_frames` frames.
    """

    def __init__(self, min_frames: int = 5, hold_frames: int = 10, max_shift_px: float = 80.0):
        self.min_frames = min_frames
        self.hold_frames = hold_frames
        self.max_shift_px = max_shift_px
        self._target: Detection | None = None
        self._pending: Detection | None = None
        self._pending_count = 0
        self._missed = 0

    def _same(self, a: Detection, b: Detection) -> bool:
        return a.label == b.label and math.dist(a.center, b.center) <= self.max_shift_px

    def update(self, candidate: Detection | None) -> Detection | None:
        if candidate is None:
            self._missed += 1
            self._pending, self._pending_count = None, 0
            if self._missed > self.hold_frames:
                self._target = None
            return self._target
        self._missed = 0
        if self._target is not None and self._same(candidate, self._target):
            self._target = candidate  # follow the object as it moves
            self._pending, self._pending_count = None, 0
            return self._target
        if self._pending is not None and self._same(candidate, self._pending):
            self._pending_count += 1
        else:
            self._pending_count = 1
        self._pending = candidate
        if self._pending_count >= self.min_frames:
            self._target = candidate
            self._pending, self._pending_count = None, 0
        return self._target
