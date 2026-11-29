"""One frame in, one FrameResult out. No camera and no window in here."""
import time
from dataclasses import dataclass

import numpy as np

from gaze.calibration import GazeMapper
from gaze.detection import Detection
from gaze.selection import describe, match_detection, select_object
from gaze.smoothing import AttentionTracker, EmaSmoother


@dataclass(frozen=True)
class FrameResult:
    frame: np.ndarray  # mirrored BGR frame
    features: np.ndarray | None  # [yaw, pitch, eye_h, eye_v]
    gaze_raw: tuple[float, float] | None  # mapper output
    gaze: tuple[float, float] | None  # smoothed
    detections: list[Detection]
    candidate: Detection | None  # selected object before the stability filter
    target: Detection | None  # attended object after the filter, matched to this frame
    label: str | None  # e.g. "bottle (left)"
    candidate_label: str | None
    latency_ms: float
    fps: float
    face_found: bool


class Pipeline:
    def __init__(self, face, detector, mapper: GazeMapper | None = None, clock=time.perf_counter):
        self.face, self.detector, self.mapper, self._clock = face, detector, mapper, clock
        self.reset()

    def set_mapper(self, mapper: GazeMapper | None) -> None:
        self.mapper = mapper

    def reset(self) -> None:
        self._smoother, self._tracker = EmaSmoother(), AttentionTracker()
        self._shown: Detection | None = None
        self._label: str | None = None
        self._fps = 0.0
        self._last_start: float | None = None

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        start = self._clock()
        features = self.face.process(frame_bgr)
        gaze_raw = None
        if features is not None and self.mapper is not None:
            gaze_raw = self.mapper.predict(features)
        gaze = self._smoother.update(gaze_raw)
        detections = self.detector.detect(frame_bgr)
        candidate = select_object(gaze, detections)
        candidate_label = describe(candidate, detections) if candidate else None

        target = self._tracker.update(candidate)
        if target is None:
            self._shown, self._label = None, None
        else:
            matched = match_detection(target, detections, self._tracker.max_shift_px)
            if matched is not None:  # follow the same object in this frame
                self._shown, self._label = matched, describe(matched, detections)
            elif self._shown is None:
                self._shown, self._label = target, target.label

        end = self._clock()
        if self._last_start is not None:
            inst = 1.0 / max(start - self._last_start, 1e-6)
            self._fps = inst if self._fps == 0.0 else 0.9 * self._fps + 0.1 * inst
        self._last_start = start
        return FrameResult(
            frame=frame_bgr, features=features, gaze_raw=gaze_raw, gaze=gaze, detections=detections,
            candidate=candidate, target=self._shown, label=self._label, candidate_label=candidate_label,
            latency_ms=(end - start) * 1000.0, fps=self._fps, face_found=features is not None,
        )
