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


def make(tmp_path, mapper=MAPPER, calibrated=True):
    pipe, clock = FakePipeline(mapper), Clock()
    ctrl = Controller(pipe, runs_dir=str(tmp_path / "runs"), calibration_path=str(tmp_path / "cal.json"),
                      meta={"camera": "test"}, clock=clock)
    ctrl.calibrated_in_session = calibrated and mapper is not None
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


# ---- packs ----
from gaze.controller import safe_name  # noqa: E402
from gaze.packs import Pack  # noqa: E402

S1 = Scenario("s1", "first", "put the bottle left", 0.5, [Step("bottle", 2.0)], {"spacing_cm": 5})
S2 = Scenario("s2", "second", "put the bottle right", 0.5, [Step("bottle", 2.0)], {"spacing_cm": 10})
PACK = Pack("p", "d", [S1, S2])


def run_scenario(ctrl, pipe, clock, t_start):
    """Press Space in setup, then feed frames until the scenario ends; returns the last ViewState."""
    clock.t = t_start
    ctrl.press_space()
    pipe.next = labelled("bottle")
    clock.t = t_start + 1.0
    ctrl.handle_frame(FRAME)
    clock.t = t_start + 3.0
    return ctrl.handle_frame(FRAME)


def test_safe_name():
    assert safe_name("Ann B") == "Ann_B" and safe_name("a/b") == "a_b"
    assert "/" not in safe_name("../../etc") and "." not in safe_name("../../etc")
    assert safe_name("   ") == "anonymous" and safe_name("") == "anonymous"
    assert safe_name("Max_1-ok") == "Max_1-ok"


def test_pack_refused_without_calibration_or_participant(tmp_path):
    ctrl, _, _ = make(tmp_path, mapper=None)
    with pytest.raises(ValueError, match="calibrate first"):
        ctrl.start_pack(PACK, "Ann")
    ctrl2, _, _ = make(tmp_path)
    with pytest.raises(ValueError, match="participant"):
        ctrl2.start_pack(PACK, "  ")


def test_pack_runs_scenarios_in_order_with_setup_waits(tmp_path):
    ctrl, pipe, clock = make(tmp_path)
    ctrl.start_pack(PACK, "Ann B")
    view = ctrl.handle_frame(FRAME)
    assert view.mode == "setup" and "s1" in view.instruction and "put the bottle left" in view.instruction
    view = run_scenario(ctrl, pipe, clock, 0.0)
    assert view.mode == "setup" and view.summary is not None and "s2" in view.instruction
    view = run_scenario(ctrl, pipe, clock, 10.0)
    assert view.mode == "sandbox" and "Pack finished" in view.status
    runs = sorted((tmp_path / "runs").iterdir())
    assert len(runs) == 2
    metas = [json.loads((r / "meta.json").read_text()) for r in runs]
    by_name = {m["scenario"]["name"]: m for m in metas}
    assert by_name["s1"]["participant"] == "Ann B" and by_name["s1"]["pack"] == "p"
    assert by_name["s1"]["params"] == {"spacing_cm": 5} and by_name["s2"]["params"] == {"spacing_cm": 10}
    assert all(m["completed"] for m in metas)


def test_abort_pack_mid_run_keeps_finished_runs_and_marks_current_incomplete(tmp_path):
    ctrl, pipe, clock = make(tmp_path)
    ctrl.start_pack(PACK, "Ann")
    run_scenario(ctrl, pipe, clock, 0.0)  # s1 finished
    clock.t = 10.0
    ctrl.press_space()  # s2 starts
    pipe.next = labelled("bottle")
    clock.t = 11.0
    ctrl.handle_frame(FRAME)
    ctrl.stop_experiment()
    assert ctrl.handle_frame(FRAME).mode == "sandbox"
    ctrl.press_space()  # nothing may restart
    assert ctrl.handle_frame(FRAME).mode == "sandbox"
    metas = {json.loads((r / "meta.json").read_text())["scenario"]["name"]: json.loads((r / "meta.json").read_text())
             for r in (tmp_path / "runs").iterdir()}
    assert metas["s1"]["completed"] is True and metas["s2"]["completed"] is False


def test_cancel_in_setup_aborts_pack(tmp_path):
    ctrl, pipe, clock = make(tmp_path)
    ctrl.start_pack(PACK, "Ann")
    run_scenario(ctrl, pipe, clock, 0.0)
    ctrl.cancel()
    assert ctrl.handle_frame(FRAME).mode == "sandbox"
    assert len(list((tmp_path / "runs").iterdir())) == 1


def test_pack_needs_a_calibration_made_in_this_session(tmp_path):
    ctrl, _, _ = make(tmp_path, calibrated=False)  # a mapper is loaded from an earlier session
    with pytest.raises(ValueError, match="calibrate"):
        ctrl.start_pack(PACK, "Ann")
    ctrl.calibrated_in_session = True
    ctrl.start_pack(PACK, "Ann")


def test_in_app_calibration_unlocks_pack_and_stamps_the_time(tmp_path):
    ctrl, pipe, _ = make(tmp_path, mapper=None)
    calibrate(ctrl, pipe)
    assert ctrl.calibrated_in_session
    ctrl.start_pack(PACK, "Ann")
    assert "created" in GazeMapper.load_meta(str(tmp_path / "cal.json"))
