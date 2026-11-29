import json
import zipfile
from datetime import datetime

import pytest

from gaze.aggregate import aggregate
from gaze.export import export_results
from gaze.recorder import RunRecorder

NOW = lambda: datetime(2026, 12, 3, 10, 0, 0)  # noqa: E731


def make_run(runs_dir, scenario="two-bottles-20cm", participant="Ann", hit=0.8, completed=True, minute=0):
    meta = {
        "participant": participant, "pack": "standard", "params": {"spacing_cm": 20, "distance_cm": 100, "lighting": "normal"},
        "scenario": {"name": scenario}, "calibration_errors": {"train_px": 12.0, "leave_one_out_px": 20.0, "samples": 9},
    }
    rec = RunRecorder(str(runs_dir), scenario, meta, now=lambda: datetime(2026, 12, 3, 10, minute, 0))
    summary = {"overall": {"frames_scored": 100, "hits": 80, "hit_rate": hit, "hits_class": 90, "hit_rate_class": 0.9, "no_face_frames": 2}}
    rec.finish(summary, completed=completed)
    return rec.path


def test_export_contains_runs_calibration_and_system_info(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs)
    cal = tmp_path / "calibration.json"
    cal.write_text("{}")
    out = export_results(str(runs), str(cal), str(tmp_path / "exports"), "Ann B/x", now=NOW)
    assert out.name == "results-Ann_B_x-20261203-100000.zip"
    names = zipfile.ZipFile(out).namelist()
    assert any(n.endswith("meta.json") and n.startswith("runs/") for n in names)
    assert any(n.endswith("frames.csv") for n in names)
    assert "calibration.json" in names and "system.json" in names
    system = json.loads(zipfile.ZipFile(out).read("system.json"))
    assert "python" in system and "platform" in system


def test_export_without_runs_raises(tmp_path):
    (tmp_path / "runs").mkdir()
    with pytest.raises(ValueError, match="no runs"):
        export_results(str(tmp_path / "runs"), None, str(tmp_path / "exports"), "Ann", now=NOW)


def test_export_without_calibration_file_still_works(tmp_path):
    make_run(tmp_path / "runs")
    out = export_results(str(tmp_path / "runs"), str(tmp_path / "missing.json"), str(tmp_path / "e"), "Ann", now=NOW)
    assert "calibration.json" not in zipfile.ZipFile(out).namelist()


def test_aggregate_zip_and_folder(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs, scenario="a", participant="Ann", hit=0.8, minute=1)
    make_run(runs, scenario="b", participant="Ann", hit=0.6, minute=2)
    zip_path = export_results(str(runs), None, str(tmp_path / "e"), "Ann", now=NOW)
    rows, messages = aggregate([str(zip_path)])
    assert sorted(r["scenario"] for r in rows) == ["a", "b"] and messages == []
    row = next(r for r in rows if r["scenario"] == "a")
    assert row["participant"] == "Ann" and row["hit_rate"] == 0.8 and row["hit_rate_class"] == 0.9
    assert row["spacing_cm"] == 20 and row["distance_cm"] == 100 and row["lighting"] == "normal"
    assert row["calib_loo_px"] == 20.0
    rows_folder, _ = aggregate([str(runs)])
    assert len(rows_folder) == 2


def test_aggregate_reports_bad_inputs_without_stopping(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs, scenario="good")
    make_run(runs, scenario="partial", completed=False, minute=1)
    broken = runs / "20261203-101000-broken"
    broken.mkdir()
    (broken / "frames.csv").write_text("x")  # run without meta.json
    corrupt = tmp_path / "corrupt.zip"
    corrupt.write_bytes(b"not a zip")
    rows, messages = aggregate([str(runs), str(corrupt)])
    assert [r["scenario"] for r in rows] == ["good"]
    text = " ".join(messages)
    assert "corrupt.zip" in text and "broken" in text and "partial" in text
