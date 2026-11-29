"""Calibration: a linear map from the 4 gaze features to a pixel in the camera frame."""
import json

import numpy as np

MIN_SAMPLES = 6  # 5 weights per axis (4 features + bias) need at least 6 samples to be meaningful
# Typical size of each feature (deg, deg, ratio, ratio); used to compare their spread on one scale.
FEATURE_SCALES = np.array([1.0, 1.0, 0.02, 0.02])
MIN_SPREAD = 0.01  # in scaled units: samples that vary less than this in some direction are degenerate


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
        centered = (features - features.mean(axis=0)) / FEATURE_SCALES
        spread = np.linalg.svd(centered / np.sqrt(len(features)), compute_uv=False)
        if spread.min() < MIN_SPREAD:
            raise ValueError("calibration samples are degenerate: look at objects in different places")
        design = np.hstack([features, np.ones((len(features), 1))])
        weights, *_ = np.linalg.lstsq(design, points, rcond=None)
        return cls(weights)

    def predict(self, features: np.ndarray) -> tuple[float, float]:
        x, y = np.append(np.asarray(features, dtype=float), 1.0) @ self.weights
        return float(x), float(y)

    def save(self, path: str, meta: dict | None = None) -> None:
        """Weights plus optional metadata (calibration errors, sample count)."""
        with open(path, "w") as f:
            json.dump({"weights": self.weights.tolist(), "meta": meta or {}}, f)

    @staticmethod
    def load_meta(path: str) -> dict:
        with open(path) as f:
            return json.load(f).get("meta", {})

    @classmethod
    def load(cls, path: str) -> "GazeMapper":
        with open(path) as f:
            return cls(np.array(json.load(f)["weights"]))


def count_distinct_points(points, min_dist: float = 30.0) -> int:
    """Number of target positions that are at least min_dist pixels apart (greedy)."""
    kept: list[tuple[float, float]] = []
    for p in points:
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= min_dist for q in kept):
            kept.append(p)
    return len(kept)


def leave_one_out_error(features: np.ndarray, points: np.ndarray) -> float:
    """Mean pixel error when each sample is predicted by a mapper fitted without it."""
    features, points = np.asarray(features, dtype=float), np.asarray(points, dtype=float)
    errors = []
    for i in range(len(features)):
        keep = np.arange(len(features)) != i
        mapper = GazeMapper.fit(features[keep], points[keep])
        errors.append(np.hypot(*(np.array(mapper.predict(features[i])) - points[i])))
    return float(np.mean(errors))
