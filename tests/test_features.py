import math

import numpy as np
import pytest

from gaze.features import build_feature_vector, eye_ratios, head_yaw_pitch

# (outer/inner corner A, corner B, iris, upper lid, lower lid) landmark ids per eye
RIGHT = dict(corners=(33, 133), iris=468, lids=(159, 145), cx=0.4)
LEFT = dict(corners=(362, 263), iris=473, lids=(386, 374), cx=0.6)


def make_landmarks(iris_dx=0.0, iris_dy=0.0):
    """Synthetic 478 landmarks: each eye 0.10 wide and 0.04 tall, iris offset by (dx, dy)."""
    lm = np.zeros((478, 3))
    for eye in (RIGHT, LEFT):
        cx, cy = eye["cx"], 0.5
        lm[eye["corners"][0]] = (cx - 0.05, cy, 0)
        lm[eye["corners"][1]] = (cx + 0.05, cy, 0)
        lm[eye["lids"][0]] = (cx, cy - 0.02, 0)
        lm[eye["lids"][1]] = (cx, cy + 0.02, 0)
        lm[eye["iris"]] = (cx + iris_dx, cy + iris_dy, 0)
    return lm


def rot_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.eye(4)
    m[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return m


def rot_x(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
    return m


def test_eye_ratios_centered_iris_is_half_half():
    h, v = eye_ratios(make_landmarks())
    assert h == pytest.approx(0.5)
    assert v == pytest.approx(0.5)


def test_eye_ratios_iris_shifted_toward_larger_x():
    assert eye_ratios(make_landmarks(iris_dx=0.02))[0] > 0.5
    assert eye_ratios(make_landmarks(iris_dx=-0.02))[0] < 0.5


def test_eye_ratios_iris_up_gives_smaller_v():
    assert eye_ratios(make_landmarks(iris_dy=-0.01))[1] < 0.5
    assert eye_ratios(make_landmarks(iris_dy=0.01))[1] > 0.5


def test_eye_ratios_work_on_2d_landmarks():
    assert eye_ratios(make_landmarks()[:, :2]) == pytest.approx((0.5, 0.5))


def test_head_yaw_pitch_identity_is_zero():
    assert head_yaw_pitch(np.eye(4)) == pytest.approx((0.0, 0.0))


def test_head_yaw_for_20_degree_rotation_about_y():
    yaw, pitch = head_yaw_pitch(rot_y(20))
    assert yaw == pytest.approx(20.0)
    assert pitch == pytest.approx(0.0, abs=1e-6)


def test_head_pitch_for_15_degree_rotation_about_x():
    yaw, pitch = head_yaw_pitch(rot_x(15))
    assert pitch == pytest.approx(15.0)
    assert yaw == pytest.approx(0.0, abs=1e-6)


def test_head_yaw_pitch_ignores_translation():
    m = rot_y(10)
    m[:3, 3] = (5.0, -3.0, 40.0)
    assert head_yaw_pitch(m)[0] == pytest.approx(10.0)


def test_build_feature_vector_order():
    vec = build_feature_vector(make_landmarks(), rot_y(20))
    assert vec.shape == (4,)
    assert vec == pytest.approx([20.0, 0.0, 0.5, 0.5], abs=1e-6)


def test_eye_ratios_closed_lids_return_none():
    lm = make_landmarks()
    for eye in (RIGHT, LEFT):  # lids meet: blink
        lm[eye["lids"][0]] = lm[eye["lids"][1]]
    assert eye_ratios(lm) is None


def test_build_feature_vector_is_none_on_blink():
    lm = make_landmarks()
    for eye in (RIGHT, LEFT):
        lm[eye["lids"][0]] = lm[eye["lids"][1]]
    assert build_feature_vector(lm, rot_y(5)) is None
