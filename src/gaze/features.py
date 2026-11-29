"""Pure geometry: turn face landmarks and head pose into 4 gaze features."""
import math

import numpy as np

# Landmark ids of the MediaPipe face mesh (478 points, with iris), see
# https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
RIGHT_EYE_CORNERS = (33, 133)
RIGHT_EYE_LIDS = (159, 145)  # upper, lower
RIGHT_IRIS = 468
LEFT_EYE_CORNERS = (362, 263)
LEFT_EYE_LIDS = (386, 374)  # upper, lower
LEFT_IRIS = 473


def _eye_ratio(lm: np.ndarray, corners, lids, iris) -> tuple[float, float]:
    xs = sorted(lm[c][0] for c in corners)  # min/max so mirroring does not matter
    h = (lm[iris][0] - xs[0]) / (xs[1] - xs[0])
    upper, lower = lm[lids[0]][1], lm[lids[1]][1]
    v = (lm[iris][1] - upper) / (lower - upper)
    return float(h), float(v)


def eye_ratios(landmarks: np.ndarray) -> tuple[float, float]:
    """Iris position inside the eye opening, averaged over both eyes.

    h: 0 = iris at the smaller-x corner, 1 = at the larger-x corner.
    v: 0 = iris at the upper lid, 1 = at the lower lid.
    """
    rh, rv = _eye_ratio(landmarks, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_IRIS)
    lh, lv = _eye_ratio(landmarks, LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_IRIS)
    return (rh + lh) / 2, (rv + lv) / 2


def head_yaw_pitch(matrix: np.ndarray) -> tuple[float, float]:
    """Head yaw and pitch in degrees from the 4x4 facial transformation matrix.

    Convention (column vectors, upper-left 3x3 = rotation R): yaw is the rotation about
    the y axis and pitch the rotation about the x axis, right-hand rule, so
    yaw = atan2(R[0,2], R[2,2]) and pitch = atan2(-R[1,2], R[2,2]). Translation is ignored.
    The signs only need to be consistent, because calibration absorbs them.
    """
    r = np.asarray(matrix)[:3, :3]
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.atan2(-r[1, 2], r[2, 2]))
    return yaw, pitch


def build_feature_vector(landmarks: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """[head_yaw_deg, head_pitch_deg, eye_h, eye_v]."""
    yaw, pitch = head_yaw_pitch(matrix)
    h, v = eye_ratios(landmarks)
    return np.array([yaw, pitch, h, v])
