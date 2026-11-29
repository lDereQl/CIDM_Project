import csv
import json

import numpy as np
import pytest
from test_calib_session import ROUNDS_3, features_for, result

from gaze.calibration import GazeMapper
from gaze.controller import Controller
from gaze.scenarios import Scenario, Step

FRAME = np.zeros((10, 10, 3), dtype=np.uint8)
MAPPER = GazeMapper(np.zeros((5, 2)))


class FakePipeline:
    def __init__(self, mapper=None):
        self.mapper = mapper
        self.next = result()
        self.resets = 0

    def process(self, frame):
        return self.next

    def set_mapper(self, mapper):
        self.mapper = mapper

    def reset(self):
        self.resets += 1


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def make(tmp_path, mapper=MAPPER):
    pipe, clock = FakePipeline(mapper), Clock()
    ctrl = Controller(pipe, runs_dir=str(tmp_path / "runs"), calibration_path=str(tmp_path / "cal.json"),
                      meta={"camera": "test"}, clock=clock)
    return ctrl, pipe, clock


SCENARIO = Scenario("tiny", "d", "s", 0.5, [Step("bottle", 2.0)])


def labelled(label="bottle"):
    r = result(features=np.zeros(4))
    return type(r)(**{**r.__dict__, "label": label})


def test_sandbox_passes_result_through(tmp_path):
    ctrl, pipe, _ = make(tmp_path)
    view = ctrl.handle_frame(FRAME)
    assert view.mode == "sandbox" and view.result is pipe.next and view.summary is None


def test_experiment_refused_without_calibration(tmp_path):
    ctrl, _, _ = make(tmp_path, mapper=None)
    with pytest.raises(ValueError, match="calibrate first"):
        ctrl.start_experiment(SCENARIO)


def test_experiment_runs_to_completion_and_writes_files(tmp_path):
    ctrl, pipe, clock = make(tmp_path)
    ctrl.start_experiment(SCENARIO, notes="dim light")
    pipe.next = labelled("bottle")
    clock.t = 1.0
    view = ctrl.handle_frame(FRAME)
    assert view.mode == "experiment" and "bottle" in view.instruction
    clock.t = 1.5
    ctrl.handle_frame(FRAME)
    clock.t = 3.0
    view = ctrl.handle_frame(FRAME)
    assert view.mode == "sandbox"
    assert view.summary["overall"]["hit_rate"] == 1.0 and view.summary["overall"]["frames_scored"] == 2
    assert ctrl.handle_frame(FRAME).summary is None
    (run,) = (tmp_path / "runs").iterdir()
    with open(run / "frames.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 2
    meta = json.loads((run / "meta.json").read_text())
    assert meta["completed"] is True and meta["notes"] == "dim light" and meta["camera"] == "test"
    assert meta["scenario"]["name"] == "tiny"


def test_stop_experiment_writes_partial_run_with_completed_false(tmp_path):
    ctrl, pipe, clock = make(tmp_path)
    ctrl.start_experiment(SCENARIO)
    pipe.next = labelled("bottle")
    clock.t = 1.0
    ctrl.handle_frame(FRAME)
    ctrl.stop_experiment()
    assert ctrl.handle_frame(FRAME).mode == "sandbox"
    (run,) = (tmp_path / "runs").iterdir()
    assert json.loads((run / "meta.json").read_text())["completed"] is False


def test_cannot_start_experiment_twice(tmp_path):
    ctrl, _, _ = make(tmp_path)
    ctrl.start_experiment(SCENARIO)
    with pytest.raises(ValueError):
        ctrl.start_experiment(SCENARIO)


def test_calibration_done_sets_mapper_and_saves_file(tmp_path):
    ctrl, pipe, _ = make(tmp_path, mapper=None)
    ctrl.start_calibration()
    for dets in ROUNDS_3:
        pipe.next = result(detections=dets)
        assert ctrl.handle_frame(FRAME).mode == "calibrating"
        ctrl.press_space()
        for det in dets:
            ctrl.press_space()
            for _ in range(10):
                pipe.next = result(features=features_for(det))
                view = ctrl.handle_frame(FRAME)
    assert view.mode == "sandbox"
    assert pipe.mapper is not None
    assert (tmp_path / "cal.json").exists()
    assert "Calibrated" in view.status


def test_cancel_calibration_keeps_previous_mapper(tmp_path):
    ctrl, pipe, _ = make(tmp_path)
    ctrl.start_calibration()
    ctrl.cancel()
    assert pipe.mapper is MAPPER
    assert ctrl.handle_frame(FRAME).mode == "sandbox"


def test_calibration_feedback_reaches_the_view(tmp_path):
    ctrl, pipe, _ = make(tmp_path, mapper=None)
    ctrl.start_calibration()
    pipe.next = result(detections=[ROUNDS_3[0][0]])
    ctrl.handle_frame(FRAME)
    ctrl.press_space()
    assert "Need at least 3" in ctrl.handle_frame(FRAME).instruction


def calibrate(ctrl, pipe):
    ctrl.start_calibration()
    for dets in ROUNDS_3:
        pipe.next = result(detections=dets)
        ctrl.handle_frame(FRAME)
        ctrl.press_space()
        for det in dets:
            ctrl.press_space()
            for _ in range(10):
                pipe.next = result(features=features_for(det))
                ctrl.handle_frame(FRAME)


def test_calibration_errors_survive_an_app_restart(tmp_path):
    ctrl, pipe, _ = make(tmp_path, mapper=None)
    calibrate(ctrl, pipe)
    ctrl2, pipe2, _ = make(tmp_path, mapper=None)
    ctrl2.load_calibration(str(tmp_path / "cal.json"))
    ctrl2.start_experiment(SCENARIO)
    ctrl2.stop_experiment()
    (run,) = (tmp_path / "runs").iterdir()
    errors = json.loads((run / "meta.json").read_text())["calibration_errors"]
    assert errors["train_px"] is not None and errors["samples"] == 9
