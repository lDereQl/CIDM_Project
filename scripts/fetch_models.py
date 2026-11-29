"""Download the MediaPipe face landmarker model into models/ (YOLO weights download on first use)."""
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
DEST = Path("models/face_landmarker.task")

if DEST.exists():
    print(f"{DEST} already exists, skipping")
else:
    DEST.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, DEST)
    print(f"downloaded {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
