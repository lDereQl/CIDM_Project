import numpy as np
import pytest

from gaze.calibration import GazeMapper
from gaze.detection import Detection
from gaze.pipeline import Pipeline

# gaze = (eye_h, eye_v): features [0, 0, 300, 200] -> point (300, 200)
IDENTITY = GazeMapper(np.array([[0, 0], [0, 0], [1, 0], [0, 1], [0, 0]]))
FEATURES = np.array([0.0, 0.0, 300.0, 200.0])
FRAME = np.zeros((480, 640, 3), dtype=np.uint8)

LEFT = Detection("bottle", 0.9, (250, 150, 350, 250))
RIGHT = Detection("bottle", 0.9, (450, 150, 550, 250))


class FakeFace:
    def __init__(self, features=FEATURES):
        self.features = features

    def process(self, frame):
        return self.features


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, frame):
        return list(self.detections)


class FakeClock:
    def __init__(self, step=0.05):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def make(face=None, detections=(LEFT, RIGHT), mapper=IDENTITY):
    face = face or FakeFace()
    return Pipeline(face, FakeDetector(list(detections)), mapper, clock=FakeClock()), face


def run(pipe, n):
    result = None
    for _ in range(n):
        result = pipe.process(FRAME)
    return result


def test_no_mapper_returns_detections_without_gaze():
    pipe, _ = make(mapper=None)
    result = pipe.process(FRAME)
    assert result.gaze is None and result.gaze_raw is None
    assert result.detections == [LEFT, RIGHT]
    assert result.face_found


def test_mapper_gives_gaze_point():
    pipe, _ = make()
    result = pipe.process(FRAME)
    assert result.gaze_raw == pytest.approx((300.0, 200.0))
    assert result.gaze == pytest.approx((300.0, 200.0))


def test_target_appears_after_min_frames_and_is_labelled_left_right():
    pipe, _ = make()
    assert run(pipe, 4).target is None
    result = pipe.process(FRAME)
    assert result.target == LEFT
    assert result.label == "bottle (left)"
    assert result.candidate == LEFT and result.candidate_label == "bottle (left)"


def test_no_face_gives_no_gaze_and_face_found_false():
    pipe, _ = make(face=FakeFace(features=None))
    result = pipe.process(FRAME)
    assert not result.face_found
    assert result.gaze_raw is None and result.gaze is None


def test_blink_none_features_keeps_target_for_a_few_frames():
    pipe, face = make()
    assert run(pipe, 5).target == LEFT
    face.features = None
    for _ in range(3):
        result = pipe.process(FRAME)
        assert result.target == LEFT
        assert result.label == "bottle (left)"


def test_latency_and_fps_use_clock():
    pipe, _ = make()
    result = run(pipe, 3)
    assert result.latency_ms == pytest.approx(50.0)
    assert result.fps > 0


def test_reset_clears_target():
    pipe, _ = make()
    run(pipe, 5)
    pipe.reset()
    assert pipe.process(FRAME).target is None
