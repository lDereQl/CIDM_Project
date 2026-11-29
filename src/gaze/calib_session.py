"""Calibration as a state machine, so it can run in a window (or a test) without a camera.

Flow per round: place objects -> SPACE freezes them as targets -> for each target: look at it,
press SPACE, features are averaged over a few frames. Objects must be moved between rounds, so
that there are several different target positions.
"""
import numpy as np

from gaze.calibration import MIN_SAMPLES, GazeMapper, count_distinct_points, leave_one_out_error
from gaze.detection import Detection
from gaze.pipeline import FrameResult


class CalibrationSession:
    def __init__(self, rounds=3, min_objects=3, min_distinct=5, sample_frames=10, retries=3):
        self.rounds, self.min_objects, self.min_distinct = rounds, min_objects, min_distinct
        self.sample_frames, self.retries = sample_frames, retries
        self.state = "freeze"  # freeze | target | sampling | done | failed
        self.message = ""
        self.targets: list[Detection] = []
        self.mapper: GazeMapper | None = None
        self.train_error: float | None = None
        self.loo_error: float | None = None
        self._round = 0
        self._latest: list[Detection] = []
        self._idx = 0
        self._attempts = 0
        self._frames = 0
        self._collected: list[np.ndarray] = []
        self._features: list[np.ndarray] = []
        self._points: list[tuple[float, float]] = []

    @property
    def n_samples(self) -> int:
        return len(self._features)

    @property
    def current_target(self) -> Detection | None:
        if self.state in ("target", "sampling") and self._idx < len(self.targets):
            return self.targets[self._idx]
        return None

    @property
    def instruction(self) -> str:
        round_txt = f"round {self._round + 1}/{self.rounds}"
        note = f"  [{self.message}]" if self.message else ""
        if self.state == "freeze":
            return f"Place the objects ({round_txt}), then press SPACE. Move them to new places each round.{note}"
        if self.state == "target":
            return f"Look at the {self.current_target.label}, then press SPACE ({round_txt}){note}"
        if self.state == "sampling":
            return f"Keep looking at the {self.current_target.label} ..."
        return self.message

    def feed(self, result: FrameResult) -> None:
        if self.state == "freeze":
            self._latest = list(result.detections)
        elif self.state == "sampling":
            self._frames += 1
            if result.features is not None:
                self._collected.append(result.features)
            if self._frames >= self.sample_frames:
                self._finish_sample()

    def press_space(self) -> None:
        if self.state == "freeze":
            if len(self._latest) >= self.min_objects:
                self.targets, self._idx, self._attempts = list(self._latest), 0, 0
                self.state, self.message = "target", ""
            else:
                self.message = f"Need at least {self.min_objects} objects, found {len(self._latest)}."
        elif self.state == "target":
            self.state, self._frames, self._collected = "sampling", 0, []

    def _finish_sample(self) -> None:
        if len(self._collected) >= self.sample_frames // 2:
            self._features.append(np.mean(self._collected, axis=0))
            self._points.append(self.targets[self._idx].center)
            self.message = ""
            self._advance()
            return
        self._attempts += 1
        if self._attempts >= self.retries:
            self.message = f"No face while sampling the {self.targets[self._idx].label}: skipped."
            self._advance()
        else:
            self.message = "No face or eyes closed, try again."
            self.state = "target"

    def _advance(self) -> None:
        self._idx += 1
        self._attempts = 0
        if self._idx < len(self.targets):
            self.state = "target"
            return
        self._round += 1
        if self._round < self.rounds:
            self.state = "freeze"
        else:
            self._finalize()

    def _finalize(self) -> None:
        distinct = count_distinct_points(self._points)
        if distinct < self.min_distinct:
            self.state = "failed"
            self.message = (
                f"Only {distinct} different target positions, need {self.min_distinct}. "
                "Move the objects between rounds."
            )
            return
        features, points = np.array(self._features), np.array(self._points)
        try:
            self.mapper = GazeMapper.fit(features, points)
            if len(features) > MIN_SAMPLES:  # leave-one-out refits on one sample fewer
                self.loo_error = leave_one_out_error(features, points)
        except ValueError as err:
            self.mapper, self.state, self.message = None, "failed", f"Calibration failed: {err}"
            return
        errors = [np.hypot(*(np.array(self.mapper.predict(f)) - np.array(p))) for f, p in zip(features, points)]
        self.train_error = float(np.mean(errors))
        self.state = "done"
        loo = f", {self.loo_error:.1f} px leave-one-out" if self.loo_error is not None else ""
        self.message = f"Calibrated: {len(features)} samples, {self.train_error:.1f} px on samples{loo}."
