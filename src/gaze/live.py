"""Live demo: python -m gaze.live --mapper calibration.json [--log out.csv] [--camera 0]"""
import argparse
import time

import cv2

from gaze.calibration import GazeMapper
from gaze.camera import open_camera
from gaze.detection import ObjectDetector
from gaze.face import FaceTracker
from gaze.logging_csv import FrameLogger
from gaze.overlay import draw_frame
from gaze.selection import describe, match_detection, select_object
from gaze.smoothing import AttentionTracker, EmaSmoother


def main() -> None:
    parser = argparse.ArgumentParser(description="Live gaze and object-of-attention demo")
    parser.add_argument("--mapper", required=True, help="calibration JSON from gaze.calibrate")
    parser.add_argument("--log", help="write a per-frame CSV log here")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    try:
        mapper = GazeMapper.load(args.mapper)
        cap = open_camera(args.camera)
    except (OSError, RuntimeError, KeyError) as err:
        raise SystemExit(f"Cannot start: {err}")
    face, detector = FaceTracker(), ObjectDetector()
    smoother, tracker = EmaSmoother(), AttentionTracker()
    logger = FrameLogger(args.log) if args.log else None

    fps, last, frame_idx = 0.0, time.perf_counter(), 0
    shown, label = None, None  # target as seen in the current frame, and its text
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror once; all coordinates live in this frame
            features = face.process(frame)
            gaze = mapper.predict(features) if features is not None else None
            gaze = smoother.update(gaze)
            detections = detector.detect(frame)
            target = tracker.update(select_object(gaze, detections))
            if target is None:
                shown, label = None, None
            else:
                matched = match_detection(target, detections, tracker.max_shift_px)
                if matched is not None:  # held target: follow the same object in this frame
                    shown, label = matched, describe(matched, detections)
                elif shown is None:
                    shown, label = target, target.label

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
            last = now

            if logger:
                logger.log(frame_idx, features is not None, gaze, label, shown.box if shown else None)
            frame_idx += 1
            cv2.imshow("gaze", draw_frame(frame, detections, gaze, shown, label, fps, features is not None))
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
