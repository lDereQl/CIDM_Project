"""Integration tests with the real models (no camera needed)."""
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from gaze.detection import Detection, ObjectDetector
from gaze.face import FaceTracker

FACE_MODEL = Path("models/face_landmarker.task")
needs_model = pytest.mark.skipif(not FACE_MODEL.exists(), reason="run scripts/fetch_models.py first")


def test_detector_finds_person_in_sample_image(tmp_path):
    import cv2

    path = tmp_path / "bus.jpg"
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", path)
    frame = cv2.imread(str(path))
    detections = ObjectDetector(exclude=frozenset()).detect(frame)
    assert all(isinstance(d, Detection) for d in detections)
    assert any(d.label == "person" for d in detections)


def test_detector_excludes_person_laptop_tv_by_default(tmp_path):
    import cv2

    path = tmp_path / "bus.jpg"
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", path)
    labels = {d.label for d in ObjectDetector().detect(cv2.imread(str(path)))}
    assert labels
    assert not labels & {"person", "laptop", "tv"}


@needs_model
def test_face_tracker_returns_none_on_blank_image():
    tracker = FaceTracker(str(FACE_MODEL))
    try:
        assert tracker.process(np.zeros((480, 640, 3), dtype=np.uint8)) is None
    finally:
        tracker.close()
