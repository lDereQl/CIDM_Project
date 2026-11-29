import json

import pytest

from gaze.scenarios import ExperimentRunner, FrameScore, Scenario, Step, list_scenarios, load_scenario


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
        write(tmp_path, {"name": name, "steps": [{"target": "x", "duration_s": 1}]}, name=f"{name}.json")
    assert [s.name for s in list_scenarios(str(tmp_path))] == ["a", "b", "c"]
