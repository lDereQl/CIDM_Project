import numpy as np
import pytest

from gaze.calib_session import CalibrationSession
from gaze.detection import Detection
from gaze.pipeline import FrameResult

RNG = np.random.default_rng(0)


def box(cx, cy, label="bottle"):
    return Detection(label, 0.9, (cx - 40, cy - 40, cx + 40, cy + 40))


def result(detections=(), features=None):
    return FrameResult(
        frame=np.zeros((10, 10, 3), dtype=np.uint8), features=features, gaze_raw=None, gaze=None,
        detections=list(detections), candidate=None, target=None, label=None, candidate_label=None,
        latency_ms=0.0, fps=0.0, face_found=features is not None,
    )


def features_for(det):
    x, y = det.center
    base = np.array([x / 10, y / 10, 0.3 + x / 2000, 0.3 + y / 2000])
    return base + RNG.normal(0, [1.0, 1.0, 0.02, 0.02])


def look_at(session, det, n=10, face=True):
    session.press_space()  # start sampling
    for _ in range(n):
        session.feed(result(features=features_for(det) if face else None))


def run_round(session, dets):
    session.feed(result(detections=dets))
    session.press_space()  # freeze
    assert session.state == "target"
    for det in dets:
        look_at(session, det)


ROUNDS_3 = [
    [box(100, 100, "bottle"), box(300, 100, "book"), box(500, 100, "cup")],
    [box(100, 300, "bottle"), box(300, 300, "book"), box(500, 300, "cup")],
    [box(200, 200, "bottle"), box(400, 200, "book"), box(300, 400, "cup")],
]


def test_freeze_needs_min_objects():
    s = CalibrationSession()
    s.feed(result(detections=[box(100, 100), box(300, 100)]))
    s.press_space()
    assert s.state == "freeze"
    assert "3" in s.message


def test_full_session_with_moved_objects_reaches_done():
    s = CalibrationSession(rounds=3)
    for dets in ROUNDS_3:
        run_round(s, dets)
    assert s.state == "done", s.message
    assert s.mapper is not None
    assert s.n_samples == 9
    assert np.isfinite(s.loo_error) and np.isfinite(s.train_error)


def test_six_samples_done_without_leave_one_out():
    s = CalibrationSession(rounds=2)
    for dets in ROUNDS_3[:2]:
        run_round(s, dets)
    assert s.state == "done", s.message
    assert s.loo_error is None


def test_same_positions_in_both_rounds_fails_with_different_in_message():
    s = CalibrationSession(rounds=2)
    run_round(s, ROUNDS_3[0])
    run_round(s, ROUNDS_3[0])
    assert s.state == "failed"
    assert "different" in s.message
    assert s.mapper is None


def test_no_face_while_sampling_retries_then_succeeds():
    s = CalibrationSession(rounds=1)
    dets = ROUNDS_3[0]
    s.feed(result(detections=dets))
    s.press_space()
    look_at(s, dets[0], face=False)
    assert s.state == "target" and s.current_target == dets[0]
    assert "again" in s.message
    look_at(s, dets[0])
    assert s.current_target == dets[1]
    assert s.n_samples == 1


def test_no_face_for_all_retries_skips_target():
    s = CalibrationSession(rounds=1, retries=2)
    dets = ROUNDS_3[0]
    s.feed(result(detections=dets))
    s.press_space()
    look_at(s, dets[0], face=False)
    look_at(s, dets[0], face=False)
    assert s.current_target == dets[1]
    assert s.n_samples == 0


def test_too_few_objects_message_is_part_of_the_instruction():
    s = CalibrationSession()
    s.feed(result(detections=[box(100, 100)]))
    s.press_space()
    assert "Need at least 3" in s.instruction


def test_retry_message_is_part_of_the_instruction():
    s = CalibrationSession(rounds=1)
    dets = ROUNDS_3[0]
    s.feed(result(detections=dets))
    s.press_space()
    look_at(s, dets[0], face=False)
    assert "again" in s.instruction
