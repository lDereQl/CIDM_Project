"""Per-frame CSV log (one row per frame)."""
import csv
import time

COLUMNS = ["timestamp", "frame_idx", "face_found", "gaze_x", "gaze_y", "selected_label", "x1", "y1", "x2", "y2"]


class FrameLogger:
    def __init__(self, path: str):
        self._file = open(path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)

    def log(self, frame_idx, face_found, gaze_point, target_label, target_box) -> None:
        gaze = gaze_point if gaze_point is not None else ("", "")
        box = target_box if target_box is not None else ("", "", "", "")
        self._writer.writerow(
            [time.time(), frame_idx, face_found, *gaze, target_label or "", *box]
        )

    def close(self) -> None:
        self._file.close()
