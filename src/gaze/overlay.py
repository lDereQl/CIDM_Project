"""Drawing the live view: boxes, gaze point, highlighted target. Boxes and text are green."""
import cv2
import numpy as np

GREEN = (0, 220, 0)
BLACK = (0, 0, 0)
RED = (0, 0, 255)


def put_text(img, text: str, org: tuple[int, int], scale: float = 0.6, color=GREEN, thickness: int = 2) -> None:
    """Text with a thin dark outline, so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _box(img, det, thickness):
    x1, y1, x2, y2 = (int(v) for v in det.box)
    cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, thickness)
    put_text(img, f"{det.label} {det.conf:.2f}", (x1, max(18, y1 - 8)), scale=0.55, thickness=1)


def draw_frame(frame, detections, gaze_point, target, label, fps, face_found) -> np.ndarray:
    """Return a copy of the frame with everything drawn; the input is not modified."""
    img = frame.copy()
    for det in detections:
        _box(img, det, 2)
    if target is not None:
        _box(img, target, 5)  # the attended object: same green, much thicker
        put_text(img, f"attention: {label}", (10, 65), scale=0.9)
    if gaze_point is not None:
        cv2.circle(img, (int(gaze_point[0]), int(gaze_point[1])), 8, RED, -1)
    put_text(img, f"{fps:.0f} fps", (10, 28))
    if not face_found:
        put_text(img, "no face", (10, 100), scale=0.9, color=RED)
    return img
