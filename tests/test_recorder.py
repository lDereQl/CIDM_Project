import csv
import json
from datetime import datetime

import numpy as np

from gaze.detection import Detection
from gaze.pipeline import FrameResult
from gaze.recorder import COLUMNS, RunRecorder
from gaze.scenarios import FrameScore

NOW = lambda: datetime(2026, 12, 1, 14, 30, 5)  # noqa: E731
BOTTLE = Detection("bottle", 0.91, (10.0, 20.0, 110.0, 220.0))


def make_result(face=True):
    return FrameResult(
        frame=np.zeros((10, 10, 3), dtype=np.uint8),
        features=np.array([1.5, -2.5, 0.45, 0.55]) if face else None,
        gaze_raw=(100.0, 120.0) if face else None,
        gaze=(101.0, 121.0) if face else None,
        detections=[BOTTLE],
        candidate=BOTTLE if face else None,
        target=BOTTLE if face else None,
        label="bottle" if face else None,
        candidate_label="bottle" if face else None,
        latency_ms=42.5, fps=23.0, face_found=face,
    )


def rows(rec):
    with open(rec.path / "frames.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_creates_run_folder_with_timestamp_and_scenario_name(tmp_path):
    rec = RunRecorder(str(tmp_path), "two-bottles", {}, now=NOW)
    assert rec.path.name == "20261201-143005-two-bottles"
    assert rec.path.is_dir()
    rec.finish(None)


def test_frames_csv_header_and_row_values(tmp_path):
    rec = RunRecorder(str(tmp_path), "s", {}, now=NOW)
    rec.log_frame(make_result(), FrameScore(1, "bottle", True, True), 7)
    r = rows(rec)  # flushed per row: readable before finish
    rec.finish(None)
    assert list(r[0].keys()) == COLUMNS
    row = r[0]
    assert row["frame_idx"] == "7" and row["step_index"] == "1" and row["announced_target"] == "bottle"
    assert row["scored"] == "1" and row["hit"] == "1" and row["face_found"] == "1"
    assert float(row["yaw"]) == 1.5 and float(row["eye_v"]) == 0.55
    assert float(row["gaze_x"]) == 101.0 and float(row["gaze_raw_y"]) == 120.0
    assert row["selected_label"] == "bottle" and float(row["sel_x2"]) == 110.0
    assert float(row["latency_ms"]) == 42.5 and float(row["fps"]) == 23.0


def test_no_face_row_has_empty_feature_cells(tmp_path):
    rec = RunRecorder(str(tmp_path), "s", {}, now=NOW)
    rec.log_frame(make_result(face=False), None, 0)
    rec.finish(None)
    row = rows(rec)[0]
    assert row["face_found"] == "0"
    assert row["yaw"] == "" and row["gaze_x"] == "" and row["selected_label"] == "" and row["sel_x1"] == ""
    assert row["step_index"] == "" and row["announced_target"] == "" and row["scored"] == "" and row["hit"] == ""


def test_detections_json_roundtrip(tmp_path):
    rec = RunRecorder(str(tmp_path), "s", {}, now=NOW)
    rec.log_frame(make_result(), None, 0)
    rec.finish(None)
    dets = json.loads(rows(rec)[0]["detections_json"])
    assert dets == [{"label": "bottle", "conf": 0.91, "box": [10.0, 20.0, 110.0, 220.0]}]


def test_finish_writes_meta_with_summary_notes_and_completed_flag(tmp_path):
    rec = RunRecorder(str(tmp_path), "s", {"calibration": "c.json", "distance_cm": 20}, now=NOW)
    rec.log_frame(make_result(), None, 0)
    rec.log_frame(make_result(), None, 1)
    rec.finish({"overall": {"hit_rate": 0.8}}, notes="dim light")
    meta = json.loads((rec.path / "meta.json").read_text())
    assert meta["calibration"] == "c.json" and meta["distance_cm"] == 20
    assert meta["summary"]["overall"]["hit_rate"] == 0.8
    assert meta["notes"] == "dim light"
    assert meta["completed"] is True and meta["frames_logged"] == 2
    assert meta["started"].startswith("2026-12-01T14:30:05") and "finished" in meta


def test_finish_incomplete_marks_completed_false(tmp_path):
    rec = RunRecorder(str(tmp_path), "s", {}, now=NOW)
    rec.finish(None, completed=False)
    assert json.loads((rec.path / "meta.json").read_text())["completed"] is False


def test_meta_json_exists_from_the_start_so_a_crash_loses_nothing(tmp_path):
    rec = RunRecorder(str(tmp_path), "s", {"scenario": {"name": "s"}, "notes": "n"}, now=NOW)
    meta = json.loads((rec.path / "meta.json").read_text())  # before finish()
    assert meta["completed"] is False and meta["finished"] is None
    assert meta["scenario"] == {"name": "s"} and meta["started"].startswith("2026-12-01T14:30:05")
    rec.finish(None)


def test_hit_class_column(tmp_path):
    rec = RunRecorder(str(tmp_path), "s", {}, now=NOW)
    rec.log_frame(make_result(), FrameScore(0, "bottle (left)", True, False, True), 0)
    rec.finish(None)
    row = rows(rec)[0]
    assert row["hit"] == "0" and row["hit_class"] == "1"
