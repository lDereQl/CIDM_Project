"""Webcam access with a clear error message."""
import cv2


def open_camera(index: int = 0) -> cv2.VideoCapture:
    """Open the webcam and check that it delivers a frame."""
    cap = cv2.VideoCapture(index)
    ok, _ = cap.read() if cap.isOpened() else (False, None)
    if not ok:
        cap.release()
        raise RuntimeError(
            f"Cannot read from camera {index}. On macOS check System Settings > Privacy & Security > "
            "Camera (permission for your terminal), close other apps using the camera, or try another index."
        )
    return cap
