"""MediaPipe FaceLandmarker wrapper: camera frame -> 4 gaze features."""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from gaze.features import build_feature_vector
from gaze.models import face_model_path


class FaceTracker:
    def __init__(self, model_path: str | None = None):
        model_path = model_path or face_model_path()
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),  # buffer: non-ASCII paths on Windows
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """[head_yaw, head_pitch, eye_h, eye_v], or None when no face is found."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.face_landmarks:
            return None
        landmarks = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]])
        matrix = np.array(result.facial_transformation_matrixes[0])
        return build_feature_vector(landmarks, matrix)

    def close(self) -> None:
        self._landmarker.close()
