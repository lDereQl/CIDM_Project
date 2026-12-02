"""Environment check: python -m gaze.doctor  (says in plain words what is wrong)."""
import importlib
import platform
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def with_linux_hint(message: str) -> str:
    """Linux needs a few system graphics libraries for MediaPipe and OpenCV; say how to get them."""
    if "libEGL" in message or "libGL" in message or "libGLES" in message:
        return message + "  -> Linux fix: sudo apt install libgl1 libegl1 libgles2 libglib2.0-0"
    return message


def check_import(module: str) -> Check:
    try:
        importlib.import_module(module)
    except Exception as err:  # a broken install can raise more than ImportError
        return Check(f"import {module}", False, with_linux_hint(f"cannot import {module}: {err}"))
    return Check(f"import {module}", True, "ok")


def format_report(checks: list[Check]) -> str:
    lines = [f"[{'OK' if c.ok else 'FAIL':4}] {c.name}: {c.detail}" for c in checks]
    failed = [c for c in checks if not c.ok]
    lines.append(
        "All checks passed." if not failed else f"{len(failed)} problem(s) found, fix the FAIL lines above and run again."
    )
    return "\n".join(lines)


def _camera_check(index: int = 0) -> Check:
    try:
        import cv2

        from gaze.camera import open_camera

        cap = open_camera(index)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return Check("camera", True, f"camera {index} works, {w}x{h}")
    except Exception as err:
        return Check("camera", False, str(err))


def run_checks() -> list[Check]:
    checks = [
        Check("system", True, f"{platform.platform()}, Python {platform.python_version()}"),
        Check("python version", sys.version_info >= (3, 12), f"need 3.12 or newer, have {platform.python_version()}"),
    ]
    checks += [check_import(m) for m in ("numpy", "cv2", "PIL", "tkinter", "mediapipe", "ultralytics")]
    try:
        from gaze.models import face_model_path

        checks.append(Check("face model", True, face_model_path()))
    except Exception as err:
        checks.append(Check("face model", False, str(err)))
    try:
        import numpy as np

        from gaze.face import FaceTracker

        tracker = FaceTracker()
        tracker.process(np.zeros((480, 640, 3), dtype=np.uint8))
        tracker.close()
        checks.append(Check("face tracker", True, "runs on a test image"))
    except Exception as err:
        checks.append(Check("face tracker", False, with_linux_hint(str(err))))
    try:
        from gaze.detection import ObjectDetector

        ObjectDetector()
        checks.append(Check("object detector", True, "yolo11n.pt loaded"))
    except Exception as err:
        checks.append(Check("object detector", False, f"{err} (first run needs internet to download yolo11n.pt)"))
    checks.append(_camera_check())
    return checks


def main() -> None:
    checks = run_checks()
    print(format_report(checks))
    sys.exit(0 if all(c.ok for c in checks) else 1)


if __name__ == "__main__":
    main()
