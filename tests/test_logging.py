import csv

import numpy as np

from gaze.detection import Detection
from gaze.logging_csv import FrameLogger
from gaze.overlay import draw_frame

HEADER = ["timestamp", "frame_idx", "face_found", "gaze_x", "gaze_y", "selected_label", "x1", "y1", "x2", "y2"]


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_logger_writes_header_and_rows(tmp_path):
    path = tmp_path / "log.csv"
    logger = FrameLogger(str(path))
    logger.log(0, True, (120.5, 80.25), "bottle (left)", (10.0, 20.0, 110.0, 220.0))
    logger.close()
    rows = read_rows(path)
    assert list(rows[0].keys()) == HEADER
    assert rows[0]["frame_idx"] == "0"
    assert rows[0]["face_found"] == "True"
    assert float(rows[0]["gaze_x"]) == 120.5
    assert rows[0]["selected_label"] == "bottle (left)"
    assert float(rows[0]["x2"]) == 110.0


def test_logger_handles_no_face_row(tmp_path):
    path = tmp_path / "log.csv"
    logger = FrameLogger(str(path))
    logger.log(1, False, None, None, None)
    logger.close()
    row = read_rows(path)[0]
    assert row["face_found"] == "False"
    assert row["gaze_x"] == "" and row["gaze_y"] == ""
    assert row["selected_label"] == "" and row["x1"] == ""


def test_draw_frame_does_not_modify_input_and_handles_no_face_and_no_detections():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_frame(frame, [], None, None, None, 30.0, False)
    assert out.shape == frame.shape
    assert frame.sum() == 0  # input untouched
    assert out.sum() > 0  # "no face" text and fps were drawn


def test_draw_frame_draws_target_and_gaze_point():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    target = Detection("bottle", 0.9, (100, 100, 200, 300))
    other = Detection("book", 0.8, (300, 100, 400, 300))
    out = draw_frame(frame, [target, other], (150.0, 200.0), target, "bottle (left)", 25.0, True)
    assert out.sum() > 0


def test_draw_frame_boxes_and_text_are_green_not_grey():
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)  # grey background, like the real camera view
    other = Detection("book", 0.8, (300, 100, 400, 300))
    out = draw_frame(frame, [other], None, None, None, 25.0, True)
    b, g, r = (int(v) for v in out[200, 300])  # left edge of a non-target box
    assert g > 150 and b < 60 and r < 60
    text_region = out[10:35, 10:90].reshape(-1, 3)  # the fps text
    greens = [(int(b), int(g), int(r)) for b, g, r in text_region if g > 150 and b < 60 and r < 60]
    assert greens  # fps text is drawn in green
