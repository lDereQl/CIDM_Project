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

## Window app (main way to use it)
```
uv run python -m gaze.gui
```
- **Sandbox:** the live view: object boxes, your gaze point, the attended object highlighted.
- **Calibrate:** put 3 or more objects (bottle, book, phone, cup) in view, about 1 m from the camera,
  press Space; look at each highlighted object and press Space. Repeat for 3 rounds, **moving the
  objects to new places each round**. The result is saved to `calibration.json` and loaded on the next start.
  Redo it when the camera, lighting or your seating position changes.
- **Experiment:** pick a scenario (JSON files in `scenarios/`), type notes (real distances, lighting),
  press Start. The window tells you what to look at; every frame is recorded in
  `runs/<time>-<scenario>/frames.csv` and `meta.json`, and a summary (hit rate per step) is shown at the end.
  Stop ends a run early; the partial run is kept and marked `"completed": false`.
- New scenario: copy a file in `scenarios/` and edit it (name, description, setup, `settle_s`, steps of
  `{"target": "bottle (left)", "duration_s": 6}`). The first `settle_s` seconds of each step are logged but not scored.

## Command-line tools (minimal)
```
uv run python -m gaze.calibrate --out calibration.json
uv run python -m gaze.live --mapper calibration.json [--log run.csv]
```

## Docs
Design: `docs/superpowers/specs/`, plans: `docs/superpowers/plans/`, first live test notes: `docs/first-test.md`.
