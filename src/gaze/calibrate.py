"""Live calibration: python -m gaze.calibrate --out calibration.json [--rounds 2] [--camera 0]

1. Put 3 or more objects in view and press SPACE: the detected objects are frozen as targets.
   Do not move them during calibration.
2. For each target look at the highlighted object and press SPACE. Between rounds MOVE the
   objects (the tool freezes them again), so that there are at least 5 different target positions.
   The gaze features are averaged over the next 10 frames and paired with the box center.
3. The mapper is fitted, its error on the samples is printed, and it is saved as JSON.
"""
import argparse
import sys

import cv2
import numpy as np

from gaze.calibration import MIN_SAMPLES, GazeMapper, count_distinct_points, leave_one_out_error
from gaze.camera import open_camera
from gaze.detection import Detection, ObjectDetector
from gaze.face import FaceTracker
from gaze.overlay import draw_frame

SAMPLE_FRAMES = 10
MIN_OBJECTS = 3
MIN_DISTINCT_POINTS = 5  # 5 parameters per axis need at least 5 different target positions
RETRIES = 3


def read_frame(cap) -> np.ndarray:
    ok, frame = cap.read()
    if not ok:
        sys.exit("camera stopped delivering frames")
    return cv2.flip(frame, 1)  # same mirrored frame as gaze.live


def wait_for_space(cap, draw) -> None:
    """Show frames (processed by `draw`) until SPACE is pressed; q quits."""
    while True:
        cv2.imshow("calibrate", draw(read_frame(cap)))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            return
        if key == ord("q"):
            sys.exit("calibration aborted")


def collect_features(cap, face: FaceTracker, target: Detection) -> np.ndarray | None:
    """Average the gaze features over SAMPLE_FRAMES frames with a face; None if too few faces."""
    collected = []
    for _ in range(SAMPLE_FRAMES):
        frame = read_frame(cap)
        features = face.process(frame)
        if features is not None:
            collected.append(features)
        cv2.imshow("calibrate", draw_frame(frame, [target], None, target, "recording", 0.0, features is not None))
        cv2.waitKey(1)
    return np.mean(collected, axis=0) if len(collected) >= SAMPLE_FRAMES // 2 else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate gaze using real objects")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    try:
        cap = open_camera(args.camera)
        face = FaceTracker()
    except (RuntimeError, OSError, ValueError) as err:
        sys.exit(f"Cannot start: {err}")
    detector = ObjectDetector()
    features, points = [], []
    try:
        for round_idx in range(args.rounds):
            frozen = freeze_objects(cap, detector, round_idx, args.rounds)
            for target in frozen:
                for attempt in range(RETRIES):
                    text = f"Look at the {target.label}, press SPACE (round {round_idx + 1}/{args.rounds})"

                    def show_target(frame, target=target, text=text, frozen=frozen):
                        img = draw_frame(frame, frozen, None, target, "look here", 0.0, face.process(frame) is not None)
                        cv2.putText(img, text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        return img

                    wait_for_space(cap, show_target)
                    avg = collect_features(cap, face, target)
                    if avg is not None:
                        features.append(avg)
                        points.append(target.center)
                        break
                    print(f"No face (or eyes closed) while sampling {target.label}, try again.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face.close()

    if count_distinct_points(points) < MIN_DISTINCT_POINTS:
        sys.exit(
            f"Only {count_distinct_points(points)} different target positions, need {MIN_DISTINCT_POINTS}. "
            "Move the objects between rounds and run again."
        )
    try:
        mapper = GazeMapper.fit(np.array(features), np.array(points))
        loo = leave_one_out_error(np.array(features), np.array(points)) if len(features) > MIN_SAMPLES else None
    except ValueError as err:
        sys.exit(f"Calibration failed: {err}")
    errors = [np.hypot(*(np.array(mapper.predict(f)) - np.array(p))) for f, p in zip(features, points)]
    mapper.save(args.out, meta={"train_px": float(np.mean(errors)), "leave_one_out_px": loo, "samples": len(features)})
    print(
        f"Saved {args.out}: {len(features)} samples, mean error {np.mean(errors):.1f} px on the samples, "
        + (f"{loo:.1f} px leave-one-out (the honest estimate)" if loo is not None else "too few samples for leave-one-out")
    )


def freeze_objects(cap, detector: ObjectDetector, round_idx: int, rounds: int) -> list[Detection]:
    """Show live detections until SPACE; need at least MIN_OBJECTS objects."""
    while True:
        held: list[Detection] = []

        def show(frame):
            held[:] = detector.detect(frame)
            text = f"Round {round_idx + 1}/{rounds}: place objects ({len(held)} found, need {MIN_OBJECTS}), SPACE to freeze"
            img = draw_frame(frame, held, None, None, None, 0.0, True)
            cv2.putText(img, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return img

        wait_for_space(cap, show)
        if len(held) >= MIN_OBJECTS:
            return list(held)
        print(f"Only {len(held)} objects detected, need at least {MIN_OBJECTS}. Rearrange and retry.")


if __name__ == "__main__":
    main()
