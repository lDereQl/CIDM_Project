"""Locating the face model; it downloads itself on first use."""
import os
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
NAME = "face_landmarker.task"


def default_models_dir() -> Path:
    """GAZE_MODELS_DIR if set, else <project>/models (when run from the repo), else ./models."""
    if os.environ.get("GAZE_MODELS_DIR"):
        return Path(os.environ["GAZE_MODELS_DIR"])
    root = Path(__file__).resolve().parents[2]
    return root / "models" if (root / "pyproject.toml").exists() else Path.cwd() / "models"


def face_model_path(models_dir=None, downloader=urllib.request.urlretrieve) -> str:
    """Path of the face landmarker model, downloaded first if it is missing."""
    folder = Path(models_dir) if models_dir is not None else default_models_dir()
    target = folder / NAME
    if target.exists():
        return str(target)
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / (NAME + ".part")
    try:
        downloader(URL, str(partial))
        os.replace(partial, target)  # a half-downloaded file never looks like a finished model
    except OSError as err:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the face model ({err}). Check your internet connection and run again, "
            f"or download {URL} manually and save it as {target}"
        ) from err
    return str(target)
