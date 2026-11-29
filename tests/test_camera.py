import pytest

from gaze.camera import open_camera


def test_open_camera_bad_index_raises_clear_error():
    with pytest.raises(RuntimeError) as err:
        open_camera(99)
    assert "permission" in str(err.value).lower()
    assert "99" in str(err.value)
