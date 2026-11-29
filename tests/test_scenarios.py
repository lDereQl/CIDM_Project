import json

import pytest

from gaze.scenarios import ExperimentRunner, FrameScore, Scenario, Step, list_scenarios, load_scenario, scan_scenarios


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


SCENARIO = Scenario(
    name="two-bottles", description="d", setup="s", settle_s=1.0,
    steps=[Step("bottle (left)", 4.0), Step("bottle (right)", 4.0)],
)


def started(scenario=SCENARIO):
    clock = Clock()
    runner = ExperimentRunner(scenario, clock=clock)
    runner.start()
    return runner, clock


def test_steps_advance_by_time():
    runner, clock = started()
    clock.t = 0.5
    assert runner.tick("x", True).step_index == 0
    assert runner.current_target == "bottle (left)"
    clock.t = 4.5
    score = runner.tick("x", True)
    assert score.step_index == 1 and score.target == "bottle (right)"
    clock.t = 8.5
    assert runner.tick("x", True) == FrameScore(-1, None, False, False)


def test_settling_time_not_scored():
    runner, clock = started()
    clock.t = 0.5
    assert runner.tick("bottle (left)", True).scored is False
    clock.t = 1.5
    assert runner.tick("bottle (left)", True).scored is True


def test_hit_when_label_equals_target():
    runner, clock = started()
    clock.t = 2.0
    assert runner.tick("bottle (left)", True).hit is True
    assert runner.tick("bottle (right)", True).hit is False
    assert runner.tick(None, True).hit is False


def test_no_face_frames_not_counted_as_misses():
    runner, clock = started()
    clock.t = 2.0
    score = runner.tick(None, False)
    assert score.scored and not score.hit
    step = runner.summary()["steps"][0]
    assert step["no_face_frames"] == 1 and step["frames_scored"] == 0 and step["hit_rate"] is None


def test_finished_after_last_step():
    runner, clock = started()
    assert not runner.finished
    clock.t = 8.0
    assert runner.finished


def test_summary_overall_and_per_step():
    runner, clock = started()
    for t, label in [(2.0, "bottle (left)"), (2.5, "bottle (left)"), (3.0, "bottle (right)")]:
        clock.t = t
        runner.tick(label, True)
    clock.t = 6.0
    runner.tick("bottle (right)", True)
    summary = runner.summary()
    assert summary["scenario"] == "two-bottles"
    assert summary["steps"][0]["frames_scored"] == 3 and summary["steps"][0]["hits"] == 2
    assert summary["steps"][0]["hit_rate"] == pytest.approx(2 / 3)
    assert summary["steps"][1]["hits"] == 1 and summary["steps"][1]["hit_rate"] == 1.0
    assert summary["overall"]["frames_scored"] == 4 and summary["overall"]["hits"] == 3
    assert summary["overall"]["hit_rate"] == pytest.approx(0.75)


def test_hit_rate_none_without_scored_frames():
    runner, _ = started()
    assert runner.summary()["overall"]["hit_rate"] is None


def write(tmp_path, data, name="s.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def test_load_valid_scenario_with_defaults(tmp_path):
    path = write(tmp_path, {"name": "n", "description": "d", "steps": [{"target": "book", "duration_s": 5}]})
    sc = load_scenario(path)
    assert sc.name == "n" and sc.settle_s == 1.0 and sc.setup == ""
    assert sc.steps == [Step("book", 5.0)]


@pytest.mark.parametrize(
    "data",
    [
        {"description": "d", "steps": [{"target": "a", "duration_s": 1}]},
        {"name": "n"},
        {"name": "n", "steps": []},
        {"name": "n", "steps": [{"target": "a", "duration_s": 0}]},
        {"name": "n", "steps": [{"target": "", "duration_s": 3}]},
    ],
)
def test_load_rejects_invalid_scenarios_naming_the_file(tmp_path, data):
    path = write(tmp_path, data, name="broken.json")
    with pytest.raises(ValueError) as err:
        load_scenario(path)
    assert "broken.json" in str(err.value)


def test_list_scenarios_sorted_by_name(tmp_path):
    for name in ("b", "a", "c"):
        write(tmp_path, {"name": name, "steps": [{"target": "x", "duration_s": 3}]}, name=f"{name}.json")
    assert [s.name for s in list_scenarios(str(tmp_path))] == ["a", "b", "c"]


def test_class_level_hit_ignores_the_left_right_suffix():
    runner, clock = started()
    clock.t = 2.0
    flicker = runner.tick("bottle", True)  # the other bottle was not detected this frame
    assert flicker.hit is False and flicker.hit_class is True
    assert runner.tick("book", True).hit_class is False
    summary = runner.summary()["steps"][0]
    assert summary["hits_class"] == 1 and summary["hit_rate_class"] == pytest.approx(1 / 2)
    assert runner.summary()["overall"]["hit_rate_class"] == pytest.approx(1 / 2)


@pytest.mark.parametrize(
    "data",
    [
        {"name": "n", "steps": ["bottle", 6]},
        {"name": "n", "settle_s": "1", "steps": [{"target": "a", "duration_s": 5}]},
        {"name": "n", "settle_s": -1, "steps": [{"target": "a", "duration_s": 5}]},
        {"name": "n", "settle_s": 5, "steps": [{"target": "a", "duration_s": 5}]},
        {"name": "n", "steps": [{"target": "a", "duration_s": True}]},
        {"name": "../evil", "steps": [{"target": "a", "duration_s": 5}]},
        {"name": "a/b", "steps": [{"target": "a", "duration_s": 5}]},
    ],
)
def test_load_rejects_more_invalid_shapes_with_value_error_naming_the_file(tmp_path, data):
    path = write(tmp_path, data, name="bad.json")
    with pytest.raises(ValueError) as err:
        load_scenario(path)
    assert "bad.json" in str(err.value)


def test_scan_scenarios_skips_invalid_and_duplicate_files_and_reports_them(tmp_path):
    ok = {"name": "good", "steps": [{"target": "x", "duration_s": 3}]}
    write(tmp_path, ok, name="a.json")
    write(tmp_path, {"name": "good", "steps": [{"target": "y", "duration_s": 3}]}, name="b.json")
    write(tmp_path, {"name": "bad"}, name="c.json")
    scenarios, errors = scan_scenarios(str(tmp_path))
    assert [s.name for s in scenarios] == ["good"]
    assert any("b.json" in e and "duplicate" in e for e in errors)
    assert any("c.json" in e for e in errors)


def test_params_loaded_and_default_empty(tmp_path):
    with_params = write(tmp_path, {"name": "n", "steps": [{"target": "a", "duration_s": 5}],
                                   "params": {"spacing_cm": 20, "lighting": "normal"}}, name="p.json")
    assert load_scenario(with_params).params == {"spacing_cm": 20, "lighting": "normal"}
    without = write(tmp_path, {"name": "m", "steps": [{"target": "a", "duration_s": 5}]}, name="q.json")
    assert load_scenario(without).params == {}


@pytest.mark.parametrize("params", [[1, 2], {"a": [1]}, {"a": True}, {"a": None}])
def test_invalid_params_rejected_naming_the_file(tmp_path, params):
    path = write(tmp_path, {"name": "n", "steps": [{"target": "a", "duration_s": 5}], "params": params}, name="bad.json")
    with pytest.raises(ValueError, match="bad.json"):
        load_scenario(path)
