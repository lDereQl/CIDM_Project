"""Drawing the live view: boxes, gaze point, highlighted target."""
import cv2
import numpy as np

GREY = (160, 160, 160)
GREEN = (0, 220, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)


def _box(img, det, color, thickness):
    x1, y1, x2, y2 = (int(v) for v in det.box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(img, f"{det.label} {det.conf:.2f}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_frame(frame, detections, gaze_point, target, label, fps, face_found) -> np.ndarray:
    """Return a copy of the frame with everything drawn; the input is not modified."""
    img = frame.copy()
    for det in detections:
        _box(img, det, GREY, 1)
    if target is not None:
        _box(img, target, GREEN, 3)
        cv2.putText(img, f"attention: {label}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2)
    if gaze_point is not None:
        cv2.circle(img, (int(gaze_point[0]), int(gaze_point[1])), 8, RED, -1)
    cv2.putText(img, f"{fps:.0f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    if not face_found:
        cv2.putText(img, "no face", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2)
    return img
