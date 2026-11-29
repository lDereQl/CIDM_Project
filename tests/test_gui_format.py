from gaze.gui import format_summary

SUMMARY = {
    "scenario": "two-bottles",
    "overall": {"frames_scored": 100, "hits": 80, "hit_rate": 0.8, "no_face_frames": 3},
    "steps": [
        {"target": "bottle (left)", "frames_scored": 60, "hits": 54, "hit_rate": 0.9, "no_face_frames": 1},
        {"target": "bottle (right)", "frames_scored": 0, "hits": 0, "hit_rate": None, "no_face_frames": 2},
    ],
}


def test_format_summary_shows_overall_and_per_step():
    text = format_summary(SUMMARY)
    assert "two-bottles" in text
    assert "80.0%" in text and "80 hits" in text and "100 scored" in text
    assert "bottle (left)" in text and "90.0%" in text


def test_format_summary_handles_missing_hit_rate():
    assert "n/a" in format_summary(SUMMARY)
