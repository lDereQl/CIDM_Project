# Gaze and object-of-attention prototype

Live demo: estimates where you look with the MacBook webcam and highlights the real object under your gaze.

## Setup
```
uv venv --python 3.12
uv pip install -e . pytest
uv run python scripts/fetch_models.py     # face landmarker model into models/
uv run pytest                              # tests, no camera needed
```
macOS asks for camera permission for your terminal on the first run.

## Calibrate
Put 3 or more objects (bottle, book, phone, cup) on the desk in view, sit about 1 m from the camera:
```
uv run python -m gaze.calibrate --out calibration.json
```
SPACE freezes the detected objects; then look at each highlighted object and press SPACE. `q` quits.
Redo it whenever the camera, lighting or your seating position changes.

## Run
```
uv run python -m gaze.live --mapper calibration.json [--log run.csv]
```
`q` quits. `--log` writes one CSV row per frame (gaze point, selected object, box).

## Docs
Design: `docs/superpowers/specs/`, plan: `docs/superpowers/plans/`, first live test notes: `docs/first-test.md`.
