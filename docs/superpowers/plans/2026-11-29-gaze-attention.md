# Gaze and Object-of-Attention Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A live MacBook-webcam demo that estimates where the user looks, detects real objects in the same frame, and highlights the object the gaze lands on.

**Architecture:** Per frame: MediaPipe FaceLandmarker gives head pose and iris/eyelid landmarks, reduced to 4 gaze features. A linear calibration maps those features to a pixel position in the same camera frame. YOLO detects objects in that frame. Pure functions pick the object under the gaze point, and a small state machine smooths the choice. Object selection never touches the camera, so a second camera can be added later.

**Tech Stack:** Python 3.12 (via `uv`), `mediapipe` 0.10.x (Tasks API, FaceLandmarker), `ultralytics` (YOLO11n), `opencv-python`, `numpy`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-11-29-gaze-attention-design.md`

## Global Constraints

- Work language is English: code, comments, file names, commit messages.
- Python only, pretrained models only, runs on the author's Apple Silicon MacBook with the built-in webcam.
- One person in the frame. No second camera, no cloud services, no training.
- Code must be simple and readable: the author defends it line by line in class.
- No `CLAUDE.md` in this repo.
- Every commit message is checked before committing: it must not contain `Co-Authored-By` or any Claude attribution (`git log -1 --format=%B | grep -ic "co-authored\|claude"` must print `0`).
- Frames are mirrored once at capture (`cv2.flip(frame, 1)`). All coordinates (detections, calibration, gaze point, display) live in this mirrored frame.
- Selection stays separate from camera input: `selection.py` and `smoothing.py` import neither OpenCV capture nor MediaPipe.
- The laptop screen is not a selectable target.

## Review Focus

- No face in the frame: the app keeps running, shows "no face", selects nothing (Task 6 test).
- No objects detected: gaze point is drawn, nothing is highlighted (Task 1 test).
- Blink or one dropped frame: the current target is held, not lost (Task 2 tests).
- Gaze point outside the image: must not crash and must select nothing unless within tolerance of a box (Task 1 test).
- Degenerate calibration (fewer than 6 samples, or all samples nearly identical): rejected with a clear error (Task 3 tests).
- Camera cannot be opened (macOS permission denied, wrong index): clear error message, not a silent black window (Task 6 test).
- Two overlapping boxes under the gaze point: the smaller one wins (Task 1 test).

## File Structure

```
engineering-project/
  pyproject.toml            # pytest config, dependencies
  README.md                 # setup and run instructions
  scripts/fetch_models.py   # downloads face_landmarker.task into models/
  src/gaze/__init__.py
  src/gaze/detection.py     # Detection dataclass + ObjectDetector (YOLO)
  src/gaze/selection.py     # pure: select_object, describe
  src/gaze/smoothing.py     # EmaSmoother, AttentionTracker
  src/gaze/features.py      # pure: eye_ratios, head_yaw_pitch
  src/gaze/face.py          # FaceTracker (MediaPipe wrapper) -> features
  src/gaze/calibration.py   # GazeMapper (linear fit, save/load)
  src/gaze/overlay.py       # drawing on frames
  src/gaze/logging_csv.py   # per-frame CSV logger
  src/gaze/camera.py        # open_camera(index) with clear errors
  src/gaze/calibrate.py     # live calibration tool (python -m gaze.calibrate)
  src/gaze/live.py          # live demo (python -m gaze.live)
  tests/                    # one test file per module, no camera needed
```

---

### Task 1: Project setup, Detection, object selection

**Files:**
- Create: `pyproject.toml`, `README.md` (3-line stub), `src/gaze/__init__.py`, `src/gaze/detection.py` (dataclass only for now), `src/gaze/selection.py`, `tests/test_selection.py`
- Modify: `.gitignore` (add `models/`, `*.pt`, `runs/`)

**Interfaces:**
- Produces:
  - `Detection(label: str, conf: float, box: tuple[float, float, float, float])` frozen dataclass, box = (x1, y1, x2, y2) px; properties `center -> tuple[float, float]`, `area -> float`.
  - `select_object(point: tuple[float, float] | None, detections: list[Detection], tolerance_px: float = 40.0) -> Detection | None`
  - `describe(det: Detection, detections: list[Detection]) -> str`

- [ ] **Step 1: Environment.** `uv venv --python 3.12 && uv pip install mediapipe "ultralytics" opencv-python numpy pytest`. In `pyproject.toml` set `[tool.pytest.ini_options] pythonpath = ["src"]` and list the same dependencies. Run `uv run python -c "import mediapipe, ultralytics, cv2"`. Expected: no error. If `mediapipe` has no wheel for the chosen Python, pin another 3.x minor that does, and record the pin in `pyproject.toml`.
- [ ] **Step 2: Write failing tests** in `tests/test_selection.py`:
  - `test_point_inside_one_box_selects_it`: boxes A=(0,0,100,100), B=(200,0,300,100); point (50,50) -> A.
  - `test_overlap_picks_smaller_box`: big (0,0,200,200) and small (50,50,100,100); point (60,60) -> small.
  - `test_point_near_box_within_tolerance`: point (110,50) with A above and tolerance 40 -> A; with tolerance 5 -> None.
  - `test_nearest_box_wins_when_outside_all`: point between two boxes, closer to B -> B.
  - `test_none_point_or_no_detections_returns_none`; `test_point_outside_image_far_away_returns_none` (point (-500,-500)).
  - `test_describe_two_same_class_left_right`: two bottles at x-centers 100 and 400 -> `"bottle (left)"` and `"bottle (right)"`; a single book -> `"book"`; three bottles -> `"bottle (1 of 3 from left)"` style for each.
- [ ] **Step 3: Run** `uv run pytest tests/test_selection.py -v`. Expected: FAIL (import error).
- [ ] **Step 4: Implement** `Detection` in `detection.py` and the two functions in `selection.py`. Distance from a point to a box = 0 if inside, else Euclidean distance to the nearest edge/corner.
- [ ] **Step 5: Run** the tests. Expected: all PASS.
- [ ] **Step 6: Commit** (`git add -A; git commit -m "Add project setup and object selection"`; run the attribution check).

---

### Task 2: Smoothing and target switching

**Files:**
- Create: `src/gaze/smoothing.py`, `tests/test_smoothing.py`

**Interfaces:**
- Consumes: `Detection` from Task 1.
- Produces:
  - `EmaSmoother(alpha: float = 0.3, hold_frames: int = 10)` with `update(point: tuple[float, float] | None) -> tuple[float, float] | None`. A `None` input returns the last smoothed point for up to `hold_frames` frames, then `None`.
  - `AttentionTracker(min_frames: int = 5, hold_frames: int = 10, max_shift_px: float = 80.0)` with `update(candidate: Detection | None) -> Detection | None`. The current target changes only after the same new candidate (same label, centers within `max_shift_px`) appears `min_frames` times in a row. A `None` candidate keeps the current target for up to `hold_frames` frames, then clears it. If there is no current target, the first candidate becomes the target after `min_frames` frames as well.

- [ ] **Step 1: Write failing tests:**
  - `test_ema_first_point_passes_through`, `test_ema_smooths_jump` (second point moves only `alpha` of the way).
  - `test_ema_holds_last_point_on_none_then_gives_up` (10 `None`s keep the point, the 11th returns `None`).
  - `test_tracker_needs_min_frames_to_switch` (target A stable, candidate B for 4 frames -> still A, 5th frame -> B).
  - `test_tracker_blink_keeps_target` (A, then 3x `None`, then A -> A throughout).
  - `test_tracker_clears_after_hold` (A, then 11x `None` -> `None`).
  - `test_tracker_flicker_between_candidates_never_switches` (B, C, B, C ... -> stays A).
- [ ] **Step 2: Run** `uv run pytest tests/test_smoothing.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both classes in `smoothing.py`. Plain Python, no numpy needed.
- [ ] **Step 4: Run** the tests. Expected: all PASS.
- [ ] **Step 5: Commit.**

---

### Task 3: Calibration mapper

**Files:**
- Create: `src/gaze/calibration.py`, `tests/test_calibration.py`

**Interfaces:**
- Produces: `GazeMapper` with
  - `GazeMapper.fit(features: np.ndarray, points: np.ndarray) -> GazeMapper` — `features` shape (n, 4) = `[head_yaw_deg, head_pitch_deg, eye_h, eye_v]`; `points` shape (n, 2) = image pixels. Least squares of `[features, 1] -> (x, y)`, small ridge term allowed.
  - `predict(features: np.ndarray) -> tuple[float, float]` for one 4-vector.
  - `save(path: str) -> None`, `GazeMapper.load(path: str) -> GazeMapper` (JSON with the weights).

- [ ] **Step 1: Write failing tests:**
  - `test_fit_recovers_known_linear_map`: generate 30 random feature vectors, points = a fixed affine function of them; after `fit`, `predict` matches within 1e-3 px.
  - `test_fit_with_noise_stays_close`: same with Gaussian noise sigma 2 px; mean error < 5 px.
  - `test_fit_rejects_too_few_samples`: 5 samples -> `ValueError`.
  - `test_fit_rejects_degenerate_samples`: 20 identical feature rows -> `ValueError`.
  - `test_save_load_roundtrip`: loaded mapper predicts the same value.
- [ ] **Step 2: Run** `uv run pytest tests/test_calibration.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `GazeMapper` in `calibration.py`. Check degeneracy with `np.linalg.matrix_rank` of the design matrix (needs rank 5).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 4: Gaze features from landmarks

**Files:**
- Create: `src/gaze/features.py`, `tests/test_features.py`

**Interfaces:**
- Produces:
  - `eye_ratios(landmarks: np.ndarray) -> tuple[float, float]` — `landmarks` shape (478, 2 or 3), normalised image coordinates from FaceLandmarker. Returns the average over both eyes of `h` and `v`: `h = (iris_x - x_min) / (x_max - x_min)` using the two eye-corner landmarks (right eye 33 and 133, left eye 362 and 263; take min/max x so the result does not depend on mirroring), `v = (iris_y - upper_lid_y) / (lower_lid_y - upper_lid_y)` using lids 159/145 (right) and 386/374 (left). Iris centers are 468 (right) and 473 (left).
  - `head_yaw_pitch(matrix: np.ndarray) -> tuple[float, float]` — from the 4x4 facial transformation matrix, rotation part, degrees.
  - `build_feature_vector(landmarks, matrix) -> np.ndarray` shape (4,) = `[yaw, pitch, h, v]`.

- [ ] **Step 1: Write failing tests** with synthetic data:
  - `test_eye_ratios_centered_iris_is_half_half`: synthetic landmarks with iris midway between corners and lids -> (0.5, 0.5) within 1e-6.
  - `test_eye_ratios_iris_shifted_toward_larger_x`: iris moved toward the larger-x corner -> `h > 0.5`; toward smaller x -> `h < 0.5`.
  - `test_eye_ratios_iris_up_gives_smaller_v`.
  - `test_head_yaw_pitch_identity_is_zero`; `test_head_yaw_for_20_degree_rotation_about_y` (|yaw| ≈ 20, pitch ≈ 0); same for 15 degrees about x gives pitch. The test fixes the sign convention; document the chosen convention in the function docstring.
- [ ] **Step 2: Run** `uv run pytest tests/test_features.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the three functions. Landmark index constants go at the top of `features.py` with a comment pointing to the MediaPipe face mesh map.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 5: FaceTracker and ObjectDetector wrappers

**Files:**
- Create: `scripts/fetch_models.py`, `src/gaze/face.py`, `tests/test_integration.py`
- Modify: `src/gaze/detection.py` (add `ObjectDetector`)

**Interfaces:**
- Consumes: `build_feature_vector` (Task 4), `Detection` (Task 1).
- Produces:
  - `FaceTracker(model_path: str = "models/face_landmarker.task")` with `process(frame_bgr: np.ndarray) -> np.ndarray | None` — the 4-vector, or `None` when no face; `num_faces=1`, facial transformation matrix output enabled. Also `close()`.
  - `ObjectDetector(weights: str = "yolo11n.pt", conf: float = 0.35)` with `detect(frame_bgr: np.ndarray) -> list[Detection]`.

- [ ] **Step 1: Write `scripts/fetch_models.py`** downloading `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` to `models/face_landmarker.task` (skip if present). Run `uv run python scripts/fetch_models.py`. Expected: file exists, size > 1 MB.
- [ ] **Step 2: Write integration tests** in `tests/test_integration.py`, skipped when the model file is missing:
  - `test_detector_finds_person_in_sample_image`: download the ultralytics sample `bus.jpg` into a temp dir, `detect` returns at least one `Detection` with label `person`.
  - `test_face_tracker_returns_none_on_blank_image`: a black 480x640 image -> `None`.
- [ ] **Step 3: Run** `uv run pytest tests/test_integration.py -v`. Expected: FAIL (classes missing).
- [ ] **Step 4: Implement** `FaceTracker` (MediaPipe Tasks `FaceLandmarker`, IMAGE running mode, convert BGR to RGB) and `ObjectDetector` (ultralytics `YOLO`, map results to `Detection`, label from `model.names`).
- [ ] **Step 5: Run.** Expected: PASS.
- [ ] **Step 6: Manual check** (needs the author's face): a one-off script in `scripts/` (not committed) grabbing one webcam frame, printing the 4-vector. Expected: four finite numbers, and yaw changes sign when the head turns left versus right.
- [ ] **Step 7: Commit.**

---

### Task 6: Camera, overlay, logger, live demo

**Files:**
- Create: `src/gaze/camera.py`, `src/gaze/overlay.py`, `src/gaze/logging_csv.py`, `src/gaze/live.py`, `tests/test_camera.py`, `tests/test_logging.py`

**Interfaces:**
- Consumes: everything from Tasks 1-5.
- Produces:
  - `open_camera(index: int = 0) -> cv2.VideoCapture` — raises `RuntimeError` with a message mentioning macOS camera permission and the index when the camera cannot be opened or returns no frame.
  - `draw_frame(frame, detections, gaze_point, target, label, fps, face_found) -> np.ndarray` in `overlay.py` — draws boxes with labels, the gaze point, a highlighted target box with text such as `attention: bottle (left)`, fps, and `no face` when `face_found` is false. Draws on a copy.
  - `FrameLogger(path: str)` with `log(frame_idx: int, face_found: bool, gaze_point, target_label: str | None, target_box) -> None` and `close()`. CSV columns: `timestamp, frame_idx, face_found, gaze_x, gaze_y, selected_label, x1, y1, x2, y2`.
  - `python -m gaze.live --mapper calibration.json [--log out.csv] [--camera 0]`. Loop: capture, mirror, `FaceTracker.process`, `GazeMapper.predict`, `EmaSmoother`, `ObjectDetector.detect`, `select_object`, `AttentionTracker`, `describe`, `draw_frame`, optional log, show. `q` quits. When no face: gaze point `None`, no crash.

- [ ] **Step 1: Write failing tests:**
  - `test_open_camera_bad_index_raises_clear_error`: `open_camera(99)` raises `RuntimeError` whose message contains "permission".
  - `test_logger_writes_header_and_rows`, `test_logger_handles_no_face_row` (empty gaze and label fields).
  - `test_draw_frame_does_not_modify_input_and_handles_no_face_and_no_detections`.
- [ ] **Step 2: Run** `uv run pytest tests/test_camera.py tests/test_logging.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the modules and `live.py`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Manual check:** `uv run python -m gaze.live --mapper calibration.json` after Task 7 produced a mapper. Expected: window with boxes, gaze point, highlighted target; covering the camera or leaving the frame shows `no face` without a crash; fps visible.
- [ ] **Step 6: Commit.**

---

### Task 7: Live calibration tool and first end-to-end test

**Files:**
- Create: `src/gaze/calibrate.py`
- Modify: `README.md` (setup, calibrate, run, 5-10 lines)

**Interfaces:**
- Consumes: `FaceTracker`, `ObjectDetector`, `GazeMapper`, `open_camera`.
- Produces: `python -m gaze.calibrate --out calibration.json [--rounds 2] [--camera 0]`. The user places 3 or more objects in view. The tool detects objects, then cycles through them `rounds` times; for each it highlights one object ("look at this one, press SPACE"), and on SPACE records the 4-vector (averaged over the next 10 frames) with the object's box center as the point. At the end it fits `GazeMapper`, prints the mean error in pixels on the calibration samples, and saves JSON. If fewer than 3 objects are detected, or the fit raises `ValueError`, it prints a clear message and exits non-zero.

- [ ] **Step 1: Implement** `calibrate.py`. No unit test (needs camera); the pure fit is already covered by Task 3.
- [ ] **Step 2: Manual end-to-end run:** put 3 objects on the desk (for example two bottles and a book), run `gaze.calibrate`, then `gaze.live`. Expected: calibration prints a mean error; in live mode, looking at each object highlights it most of the time.
- [ ] **Step 3: Record the first-test result** in `docs/first-test.md`: setup, distances between objects, which objects were confused, fps, and a rough guess of the hit rate. This is the input for deciding the "works" bar and for designing the experiments.
- [ ] **Step 4: Commit** (`docs/first-test.md`, `README.md`, `src/gaze/calibrate.py`), run the attribution check.
