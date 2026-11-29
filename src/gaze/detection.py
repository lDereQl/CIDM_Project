"""Detected objects: the Detection record and the YOLO wrapper."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class ObjectDetector:
    """Pretrained YOLO object detector (COCO classes: bottle, book, cell phone, cup, ...)."""

    def __init__(self, weights: str = "yolo11n.pt", conf: float = 0.35):
        from ultralytics import YOLO  # imported here so tests of pure code stay fast

        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        result = self.model.predict(frame_bgr, conf=self.conf, verbose=False)[0]
        return [
            Detection(
                label=self.model.names[int(cls)],
                conf=float(conf),
                box=tuple(float(v) for v in xyxy),
            )
            for xyxy, conf, cls in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            )
        ]
