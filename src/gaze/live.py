"""Command-line live demo: python -m gaze.live --mapper calibration.json [--log out.csv] [--camera 0]

The window app (python -m gaze.gui) does the same and more; this stays as a minimal tool.
"""
import argparse

import cv2

from gaze.calibration import GazeMapper
from gaze.camera import open_camera
from gaze.detection import ObjectDetector
from gaze.face import FaceTracker
from gaze.logging_csv import FrameLogger
from gaze.overlay import draw_frame
from gaze.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Live gaze and object-of-attention demo")
    parser.add_argument("--mapper", required=True, help="calibration JSON from the calibration tool")
    parser.add_argument("--log", help="write a per-frame CSV log here")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    try:
        mapper = GazeMapper.load(args.mapper)
        cap = open_camera(args.camera)
    except (OSError, RuntimeError, KeyError) as err:
        raise SystemExit(f"Cannot start: {err}")
    face = FaceTracker()
    pipeline = Pipeline(face, ObjectDetector(), mapper)
    logger = FrameLogger(args.log) if args.log else None

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = pipeline.process(cv2.flip(frame, 1))  # mirror once; all coordinates live in this frame
            if logger:
                box = result.target.box if result.target else None
                logger.log(frame_idx, result.face_found, result.gaze, result.label, box)
            frame_idx += 1
            view = draw_frame(
                result.frame, result.detections, result.gaze, result.target, result.label, result.fps, result.face_found
            )
            cv2.imshow("gaze", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face.close()
        if logger:
            logger.close()


if __name__ == "__main__":
    main()
