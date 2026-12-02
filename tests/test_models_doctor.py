import cv2
import pytest

from gaze.camera import _backends
from gaze.doctor import Check, check_import, format_report
from gaze.models import face_model_path


def test_face_model_path_downloads_when_missing_and_only_once(tmp_path):
    calls = []

    def fake_download(url, dest):
        calls.append(url)
        open(dest, "wb").write(b"model")

    path = face_model_path(models_dir=tmp_path, downloader=fake_download)
    assert path.endswith("face_landmarker.task") and (tmp_path / "face_landmarker.task").read_bytes() == b"model"
    face_model_path(models_dir=tmp_path, downloader=fake_download)
    assert len(calls) == 1


def test_download_failure_gives_clear_error_and_leaves_no_partial_file(tmp_path):
    def broken(url, dest):
        open(dest, "wb").write(b"partial")
        raise OSError("no network")

    with pytest.raises(RuntimeError, match="internet"):
        face_model_path(models_dir=tmp_path, downloader=broken)
    assert not (tmp_path / "face_landmarker.task").exists()


def test_check_import_ok_and_missing():
    assert check_import("json").ok
    missing = check_import("definitely_not_a_module_xyz")
    assert not missing.ok and "definitely_not_a_module_xyz" in missing.detail


def test_format_report_lists_every_check_and_verdict():
    text = format_report([Check("python", True, "3.12"), Check("camera", False, "permission denied")])
    assert "OK" in text and "FAIL" in text and "python" in text and "camera" in text
    assert "problem" in text.splitlines()[-1].lower()
    assert "all checks passed" in format_report([Check("a", True, "")]).lower()


def test_windows_also_tries_directshow():
    assert _backends("win32") == [cv2.CAP_ANY, cv2.CAP_DSHOW]
    assert _backends("darwin") == [cv2.CAP_ANY]
    assert _backends("linux") == [cv2.CAP_ANY]


def test_linux_hint_for_missing_graphics_libraries():
    from gaze.doctor import with_linux_hint

    hint = with_linux_hint("OSError: libEGL.so.1: cannot open shared object file")
    assert "libegl1" in hint and "libEGL.so.1" in hint
    assert with_linux_hint("something else") == "something else"
