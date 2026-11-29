"""Pure functions: which detected object does a gaze point land on?"""
import math

from gaze.detection import Detection


def _distance_to_box(point: tuple[float, float], box: tuple[float, float, float, float]) -> float:
    """0 if the point is inside the box, else distance to the nearest edge or corner."""
    x, y = point
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return math.hypot(dx, dy)


def select_object(
    point: tuple[float, float] | None,
    detections: list[Detection],
    tolerance_px: float = 40.0,
) -> Detection | None:
    """Object containing the point (smallest if boxes overlap), else the nearest within tolerance."""
    if point is None or not detections:
        return None
    inside = [d for d in detections if _distance_to_box(point, d.box) == 0.0]
    if inside:
        return min(inside, key=lambda d: d.area)
    nearest = min(detections, key=lambda d: _distance_to_box(point, d.box))
    if _distance_to_box(point, nearest.box) <= tolerance_px:
        return nearest
    return None


def describe(det: Detection, detections: list[Detection]) -> str:
    """Human label such as "bottle (left)"; same-class objects are told apart by x position."""
    same = sorted((d for d in detections if d.label == det.label), key=lambda d: d.center[0])
    if len(same) <= 1:
        return det.label
    rank = same.index(det)
    if len(same) == 2:
        return f"{det.label} ({'left' if rank == 0 else 'right'})"
    return f"{det.label} ({rank + 1} of {len(same)} from left)"


def match_detection(
    target: Detection, detections: list[Detection], max_shift_px: float = 80.0
) -> Detection | None:
    """The current-frame detection of the same object as `target` (same label, nearest center)."""
    same = [d for d in detections if d.label == target.label]
    if not same:
        return None
    nearest = min(same, key=lambda d: math.dist(d.center, target.center))
    return nearest if math.dist(nearest.center, target.center) <= max_shift_px else None
