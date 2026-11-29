import pytest

from gaze.detection import Detection
from gaze.smoothing import AttentionTracker, EmaSmoother

A = Detection("bottle", 0.9, (0, 0, 100, 100))
B = Detection("book", 0.9, (300, 0, 400, 100))
C = Detection("cup", 0.9, (600, 0, 700, 100))


def feed(tracker, candidate, n):
    result = None
    for _ in range(n):
        result = tracker.update(candidate)
    return result


def established_on_a():
    tracker = AttentionTracker()
    assert feed(tracker, A, 5) == A
    return tracker


def test_ema_first_point_passes_through():
    assert EmaSmoother().update((100.0, 50.0)) == (100.0, 50.0)


def test_ema_smooths_jump():
    smoother = EmaSmoother(alpha=0.3)
    smoother.update((0.0, 0.0))
    x, y = smoother.update((100.0, 200.0))
    assert x == pytest.approx(30.0)
    assert y == pytest.approx(60.0)


def test_ema_holds_last_point_on_none_then_gives_up():
    smoother = EmaSmoother(hold_frames=10)
    smoother.update((10.0, 10.0))
    for _ in range(10):
        assert smoother.update(None) == (10.0, 10.0)
    assert smoother.update(None) is None


def test_ema_restarts_fresh_after_giving_up():
    smoother = EmaSmoother(hold_frames=2)
    smoother.update((0.0, 0.0))
    for _ in range(3):
        smoother.update(None)
    assert smoother.update((100.0, 100.0)) == (100.0, 100.0)


def test_tracker_needs_min_frames_to_become_first_target():
    tracker = AttentionTracker(min_frames=5)
    assert feed(tracker, A, 4) is None
    assert tracker.update(A) == A


def test_tracker_needs_min_frames_to_switch():
    tracker = established_on_a()
    assert feed(tracker, B, 4) == A
    assert tracker.update(B) == B


def test_tracker_blink_keeps_target():
    tracker = established_on_a()
    for _ in range(3):
        assert tracker.update(None) == A
    assert tracker.update(A) == A


def test_tracker_clears_after_hold():
    tracker = established_on_a()
    for _ in range(10):
        assert tracker.update(None) == A
    assert tracker.update(None) is None


def test_tracker_flicker_between_candidates_never_switches():
    tracker = established_on_a()
    for _ in range(6):
        assert tracker.update(B) == A
        assert tracker.update(C) == A


def test_ema_treats_non_finite_point_as_missing():
    smoother = EmaSmoother(alpha=0.3)
    smoother.update((10.0, 10.0))
    assert smoother.update((float("nan"), 5.0)) == (10.0, 10.0)
    assert smoother.update((float("inf"), 5.0)) == (10.0, 10.0)
    x, y = smoother.update((20.0, 20.0))
    assert x == pytest.approx(13.0) and y == pytest.approx(13.0)
