from gaze.detection import Detection
from gaze.selection import describe, select_object


def det(label, box, conf=0.9):
    return Detection(label=label, conf=conf, box=box)


A = det("bottle", (0, 0, 100, 100))
B = det("book", (200, 0, 300, 100))


def test_point_inside_one_box_selects_it():
    assert select_object((50, 50), [A, B]) == A


def test_overlap_picks_smaller_box():
    big = det("table", (0, 0, 200, 200))
    small = det("cup", (50, 50, 100, 100))
    assert select_object((60, 60), [big, small]) == small


def test_point_near_box_within_tolerance():
    assert select_object((110, 50), [A], tolerance_px=40) == A
    assert select_object((110, 50), [A], tolerance_px=5) is None


def test_nearest_box_wins_when_outside_all():
    assert select_object((170, 50), [A, B], tolerance_px=100) == B


def test_none_point_or_no_detections_returns_none():
    assert select_object(None, [A, B]) is None
    assert select_object((50, 50), []) is None


def test_point_outside_image_far_away_returns_none():
    assert select_object((-500, -500), [A, B]) is None


def test_describe_two_same_class_left_right():
    left = det("bottle", (50, 0, 150, 100))
    right = det("bottle", (350, 0, 450, 100))
    dets = [right, left]
    assert describe(left, dets) == "bottle (left)"
    assert describe(right, dets) == "bottle (right)"


def test_describe_single_object_has_no_position():
    assert describe(B, [A, B]) == "book"


def test_describe_three_same_class_uses_rank():
    boxes = [(0, 0, 50, 50), (100, 0, 150, 50), (200, 0, 250, 50)]
    dets = [det("bottle", b) for b in boxes]
    assert describe(dets[0], dets) == "bottle (1 of 3 from left)"
    assert describe(dets[1], dets) == "bottle (2 of 3 from left)"
    assert describe(dets[2], dets) == "bottle (3 of 3 from left)"
