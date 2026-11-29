"""Calibration: a linear map from the 4 gaze features to a pixel in the camera frame."""
import json

import numpy as np

MIN_SAMPLES = 6  # 5 weights per axis (4 features + bias) need at least 6 samples to be meaningful


class GazeMapper:
    """pixel (x, y) = [yaw, pitch, eye_h, eye_v, 1] @ weights, weights shape (5, 2)."""

    def __init__(self, weights: np.ndarray):
        self.weights = np.asarray(weights, dtype=float)

    @classmethod
    def fit(cls, features: np.ndarray, points: np.ndarray) -> "GazeMapper":
        features = np.asarray(features, dtype=float)
        points = np.asarray(points, dtype=float)
        if len(features) < MIN_SAMPLES:
            raise ValueError(f"need at least {MIN_SAMPLES} calibration samples, got {len(features)}")
        design = np.hstack([features, np.ones((len(features), 1))])
        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("calibration samples are degenerate: look at objects in different places")
        weights, *_ = np.linalg.lstsq(design, points, rcond=None)
        return cls(weights)

    def predict(self, features: np.ndarray) -> tuple[float, float]:
        x, y = np.append(np.asarray(features, dtype=float), 1.0) @ self.weights
        return float(x), float(y)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"weights": self.weights.tolist()}, f)

    @classmethod
    def load(cls, path: str) -> "GazeMapper":
        with open(path) as f:
            return cls(np.array(json.load(f)["weights"]))
