"""Webcam access with a clear error message."""
import sys

import cv2


def _backends(platform: str = sys.platform) -> list[int]:
    """Default backend first; on Windows also DirectShow, which works when the default does not."""
    return [cv2.CAP_ANY] + ([cv2.CAP_DSHOW] if platform == "win32" else [])


def open_camera(index: int = 0) -> cv2.VideoCapture:
    """Open the webcam and check that it delivers a frame."""
    for backend in _backends():
        cap = cv2.VideoCapture(index, backend)
        ok, _ = cap.read() if cap.isOpened() else (False, None)
        if ok:
            return cap
        cap.release()
    raise RuntimeError(
        f"Cannot read from camera {index}. Check the camera permission for your terminal "
        "(macOS: System Settings > Privacy & Security > Camera; Windows: Settings > Privacy > Camera), "
        "close other apps that use the camera, or try another index with --camera."
    )
