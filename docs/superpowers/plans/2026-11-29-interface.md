# Interface, Sandbox and Experiment Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One Tkinter window with Sandbox, Calibrate and Experiment modes; experiments run from JSON scenarios and record everything per frame.

**Architecture:** A camera-free `Pipeline` turns a frame into a `FrameResult`. Two state machines (`CalibrationSession`, `ExperimentRunner`) consume `FrameResult`s. A `Controller` owns them plus the recorder and is called by a worker thread; the Tkinter window only renders what the controller returns and forwards button presses.

**Tech Stack:** as before, plus Tkinter and Pillow (both already installed).

**Spec:** `docs/superpowers/specs/2026-11-29-interface-design.md` (extends `2026-11-29-gaze-attention-design.md`). Core code from `docs/superpowers/plans/2026-11-29-gaze-attention.md` already exists in `src/gaze/`.

## Global Constraints

- Same as the core plan: English everywhere, no `CLAUDE.md` in this repo, every commit message checked (`git log -1 --format=%B | grep -ic "co-authored\|claude"` prints `0`).
- Frames are mirrored once before the pipeline; all coordinates live in the mirrored frame.
- State machines and the controller take plain data and injectable clocks: no camera, no Tkinter in their tests.
- The Tkinter window never blocks on the camera or models: processing runs in a worker thread.
- Scenario files are JSON in `scenarios/`; adding one needs no code change.

## Review Focus

- Camera or processing thread dies mid-run: the window shows the error and stays usable, no frozen window.
- Experiment started without calibration: refused with a clear message (Task 5 test).
- Stop pressed mid-experiment: partial `frames.csv` and a `meta.json` marked `"completed": false` are still written (Task 4/5 tests).
- Closing the window during an experiment: the run is finished and files closed (manual check, Task 6).
- Scenario file with missing fields, empty steps, or non-positive duration: rejected with a message naming the file (Task 3 tests).
- Frames with no face during a scored window: counted separately, not as misses (Task 3 test).
- Calibration cancelled midway: previous mapper stays in use (Task 5 test).

## File Structure

```
src/gaze/pipeline.py      # FrameResult, Pipeline
src/gaze/calib_session.py # CalibrationSession (state machine)
src/gaze/scenarios.py     # Step, Scenario, load_scenario, list_scenarios, FrameScore, ExperimentRunner
src/gaze/recorder.py      # RunRecorder (frames.csv + meta.json)
src/gaze/controller.py    # ViewState, Controller
src/gaze/gui.py           # Tkinter window, worker thread (python -m gaze.gui)
src/gaze/live.py          # modified: built on Pipeline
scenarios/*.json          # starter scenarios
tests/test_pipeline.py, test_calib_session.py, test_scenarios.py, test_recorder.py, test_controller.py
```

---

### Task 1: Pipeline

**Files:** Create `src/gaze/pipeline.py`, `tests/test_pipeline.py`; Modify `src/gaze/live.py` (use `Pipeline`, keep CLI behaviour).

**Interfaces:**
- Produces:
  - `FrameResult` frozen dataclass: `frame: np.ndarray` (mirrored BGR), `features: np.ndarray | None`, `gaze_raw: tuple[float, float] | None`, `gaze: tuple[float, float] | None` (smoothed), `detections: list[Detection]`, `candidate: Detection | None` (selection before the stability filter), `target: Detection | None` (after the filter, matched to this frame), `label: str | None`, `candidate_label: str | None`, `latency_ms: float`, `fps: float`, `face_found: bool`.
  - `Pipeline(face, detector, mapper: GazeMapper | None = None, clock=time.perf_counter)`; `face.process(frame) -> features | None`, `detector.detect(frame) -> list[Detection]`; methods `set_mapper(mapper | None)`, `reset()` (fresh smoother and tracker), `process(frame_bgr) -> FrameResult`.
- Behaviour: no mapper means `gaze_raw`/`gaze` are `None` (detections still returned). Held target is matched to current detections with `match_detection` and described with `describe`; when no match exists the last shown target and label are kept until the tracker clears the target. `fps` is an exponential moving average of 1/dt using `clock`.

- [ ] **Step 1: Write failing tests** with fake face/detector objects and a fake clock. Use a mapper `GazeMapper(np.array([[0,0],[0,0],[1,0],[0,1],[0,0]]))` so features `[0,0,300,200]` give gaze `(300, 200)`:
  - `test_no_mapper_returns_detections_without_gaze`; `test_mapper_gives_gaze_point`;
  - `test_target_appears_after_min_frames_and_is_labelled_left_right` (two bottles, gaze inside the left one, feed 5 frames; label `"bottle (left)"`);
  - `test_no_face_gives_no_gaze_and_face_found_false`;
  - `test_blink_none_features_keeps_target_for_a_few_frames` (features `None` for 3 frames after the target is set: target and label stay);
  - `test_latency_and_fps_use_clock` (fake clock advancing 0.05 s per call: `latency_ms` ≈ 50, `fps` > 0);
  - `test_reset_clears_target`.
- [ ] **Step 2: Run** `uv run pytest tests/test_pipeline.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement** `pipeline.py` reusing `EmaSmoother`, `AttentionTracker`, `select_object`, `match_detection`, `describe`.
- [ ] **Step 4: Run** the new tests, then the whole suite. Expected: PASS.
- [ ] **Step 5: Refactor `live.py`** to call `Pipeline.process` (frame mirrored by the caller) and drop the duplicated logic; `uv run python -m gaze.live --help` still works.
- [ ] **Step 6: Commit.**

---

### Task 2: CalibrationSession

**Files:** Create `src/gaze/calib_session.py`, `tests/test_calib_session.py`.

**Interfaces:**
- Consumes: `FrameResult`, `GazeMapper`, `count_distinct_points`, `leave_one_out_error`.
- Produces: `CalibrationSession(rounds=2, min_objects=3, min_distinct=5, sample_frames=10, retries=3)` with
  `state` in `{"freeze", "target", "sampling", "done", "failed"}`, `instruction: str`, `targets: list[Detection]`, `current_target: Detection | None`, `mapper: GazeMapper | None`, `train_error: float | None`, `loo_error: float | None`, `message: str`, `n_samples: int`;
  `feed(result: FrameResult) -> None` (call every frame), `press_space() -> None`.
- Behaviour: `freeze`: `feed` remembers the latest detections; SPACE freezes them if at least `min_objects` (else `message` says how many are needed). `target`: SPACE starts sampling the current target. `sampling`: collects `features` from the next `sample_frames` frames; if at least half had a face (non-`None` features) the mean is stored with the target's box center, else retry (up to `retries` per target, then skip). After the last target of a round: next round starts in `freeze` (user moves objects); after the last round: fail with a message containing "different" if fewer than `min_distinct` distinct positions, else fit `GazeMapper`, compute errors; `ValueError` from the fit becomes `failed` with its message.

- [ ] **Step 1: Write failing tests** with hand-made `FrameResult`s (helper builds one from detections and features). Synthetic features: for a target centered at (x, y): `[x/10, y/10, 0.3 + x/2000, 0.3 + y/2000]` plus seeded per-frame noise (std 1.0, 1.0, 0.02, 0.02) so the fit is identifiable:
  - `test_freeze_needs_min_objects` (2 detections: SPACE keeps state `freeze`, message mentions 3);
  - `test_full_session_with_moved_objects_reaches_done` (2 rounds × 3 objects at different positions: `state == "done"`, mapper not `None`, `loo_error` finite);
  - `test_same_positions_in_both_rounds_fails_with_different_in_message`;
  - `test_no_face_while_sampling_retries_then_succeeds`;
  - `test_no_face_for_all_retries_skips_target`.
- [ ] **Step 2: Run** `uv run pytest tests/test_calib_session.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `calib_session.py`.
- [ ] **Step 4: Run** the tests and the whole suite. Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 3: Scenarios and ExperimentRunner

**Files:** Create `src/gaze/scenarios.py`, `tests/test_scenarios.py`.

**Interfaces:**
- Produces:
  - `Step(target: str, duration_s: float)`, `Scenario(name: str, description: str, setup: str, settle_s: float, steps: list[Step])` frozen dataclasses.
  - `load_scenario(path: str) -> Scenario` — JSON fields `name`, `description`, `setup` (optional, default ""), `settle_s` (optional, default 1.0), `steps` (list of `{"target": str, "duration_s": number}`). Raises `ValueError` naming the file for missing `name`/`steps`, empty steps, empty target, or `duration_s <= 0`.
  - `list_scenarios(directory: str = "scenarios") -> list[Scenario]` sorted by name; files that fail to load raise `ValueError` (not skipped silently).
  - `FrameScore(step_index: int, target: str | None, scored: bool, hit: bool)` frozen dataclass.
  - `ExperimentRunner(scenario, clock=time.monotonic)` with `start()`, `finished: bool`, `current_step_index: int`, `current_target: str | None`, `tick(label: str | None, face_found: bool) -> FrameScore`, `summary() -> dict`.
- Behaviour: steps advance by wall time from `start()`. A frame is `scored` when it is at least `settle_s` into its step. `hit` means scored, face found, and `label == target`. Scored frames without a face are counted as `no_face`, not as misses. After the last step `finished` is true and `tick` returns `FrameScore(-1, None, False, False)`. `summary()` returns `{"scenario": name, "overall": {"frames_scored", "hits", "hit_rate", "no_face_frames"}, "steps": [{"target", "frames_scored", "hits", "hit_rate", "no_face_frames"}]}`; `hit_rate` is `None` when there were no scored frames with a face.

- [ ] **Step 1: Write failing tests** with a fake clock (list-based): `test_steps_advance_by_time`, `test_settling_time_not_scored`, `test_hit_when_label_equals_target`, `test_no_face_frames_not_counted_as_misses`, `test_finished_after_last_step`, `test_summary_overall_and_per_step`, `test_hit_rate_none_without_scored_frames`; loader tests with `tmp_path`: valid file, missing steps, empty steps, zero duration, empty target (message contains the file name); `test_list_scenarios_sorted_by_name`.
- [ ] **Step 2: Run** `uv run pytest tests/test_scenarios.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `scenarios.py`.
- [ ] **Step 4: Run** the tests and the whole suite. Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 4: RunRecorder

**Files:** Create `src/gaze/recorder.py`, `tests/test_recorder.py`.

**Interfaces:**
- Consumes: `FrameResult`, `FrameScore`.
- Produces: `RunRecorder(base_dir: str, scenario_name: str, meta: dict, now=datetime.now)` with `path: Path` (`<base_dir>/<YYYYmmdd-HHMMSS>-<scenario_name>/`), `log_frame(result: FrameResult, score: FrameScore | None, frame_idx: int) -> None`, `finish(summary: dict | None, notes: str = "", completed: bool = True) -> None`.
- `frames.csv` columns: `timestamp, frame_idx, step_index, announced_target, scored, hit, face_found, yaw, pitch, eye_h, eye_v, gaze_raw_x, gaze_raw_y, gaze_x, gaze_y, candidate_label, selected_label, sel_x1, sel_y1, sel_x2, sel_y2, detections_json, latency_ms, fps`. Empty cells for missing values; `detections_json` is a JSON list of `{label, conf, box}`.
- `meta.json`: the `meta` dict plus `started`, `finished`, `completed`, `notes`, `summary`, `frames_logged`.

- [ ] **Step 1: Write failing tests:** `test_creates_run_folder_with_timestamp_and_scenario_name` (fixed `now`), `test_frames_csv_header_and_row_values`, `test_no_face_row_has_empty_feature_cells`, `test_detections_json_roundtrip`, `test_finish_writes_meta_with_summary_notes_and_completed_flag`, `test_finish_incomplete_marks_completed_false`.
- [ ] **Step 2: Run** `uv run pytest tests/test_recorder.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `recorder.py`; flush the CSV on every row so a crash loses nothing.
- [ ] **Step 4: Run** the tests and the whole suite. Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 5: Controller

**Files:** Create `src/gaze/controller.py`, `tests/test_controller.py`.

**Interfaces:**
- Consumes: Tasks 1-4.
- Produces:
  - `ViewState(result: FrameResult, mode: str, instruction: str, status: str, summary: dict | None)`; `mode` in `{"sandbox", "calibrating", "experiment"}`.
  - `Controller(pipeline, runs_dir="runs", calibration_path="calibration.json", meta: dict | None = None, clock=time.monotonic)` with
    `handle_frame(frame_bgr) -> ViewState` (called from the worker thread);
    `start_calibration()`, `press_space()`, `cancel()`;
    `start_experiment(scenario: Scenario, notes: str = "")` — raises `ValueError("calibrate first")` when the pipeline has no mapper, and `ValueError` when not in sandbox mode;
    `stop_experiment()`; `load_calibration(path) -> None`.
  - All public methods are protected by one `threading.Lock` (GUI thread and worker thread both call them).
- Behaviour: in `calibrating` each `FrameResult` goes to `CalibrationSession.feed`; on `done` the mapper is saved to `calibration_path`, set on the pipeline, mode returns to sandbox, `status` reports the two errors; on `failed` mode returns to sandbox keeping the previous mapper and `status` holds the message. `cancel()` also keeps the previous mapper. In `experiment` each frame is scored by `ExperimentRunner.tick` and logged by `RunRecorder.log_frame`; the instruction is `now look at: <target>`; when the runner finishes (or `stop_experiment()` is called) `RunRecorder.finish` runs (`completed` false for a stop), `summary` is returned once in the `ViewState`, and mode returns to sandbox. Meta passed to the recorder includes scenario fields, calibration path, calibration errors if known, and the `meta` argument.

- [ ] **Step 1: Write failing tests** with a fake pipeline whose `process` returns prepared `FrameResult`s and exposes `mapper`/`set_mapper`:
  - `test_sandbox_passes_result_through`;
  - `test_experiment_refused_without_calibration`;
  - `test_experiment_runs_to_completion_and_writes_files` (tiny scenario, fake clock; `frames.csv` and `meta.json` exist; summary hit rate as expected; mode back to sandbox);
  - `test_stop_experiment_writes_partial_run_with_completed_false`;
  - `test_cannot_start_experiment_twice`;
  - `test_calibration_done_sets_mapper_and_saves_file` (synthetic session like Task 2);
  - `test_cancel_calibration_keeps_previous_mapper`.
- [ ] **Step 2: Run** `uv run pytest tests/test_controller.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `controller.py`.
- [ ] **Step 4: Run** the tests and the whole suite. Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 6: Tkinter window, starter scenarios, README

**Files:** Create `src/gaze/gui.py`, `scenarios/two-bottles-20cm.json`, `scenarios/two-bottles-5cm.json`, `scenarios/three-objects.json`; Modify `README.md`, `docs/first-test.md` (point to the GUI).

**Interfaces:**
- Consumes: `Controller`, `Pipeline`, `FaceTracker`, `ObjectDetector`, `open_camera`, `draw_frame`, `list_scenarios`.
- Produces: `python -m gaze.gui [--camera 0] [--runs runs] [--calibration calibration.json]`. Window: video canvas (mirrored frame drawn by `draw_frame`), a large instruction line, a status line, buttons `Calibrate`, `Confirm (Space)`, `Cancel`, a scenario dropdown with `Start experiment` and `Stop`, a notes entry (stored in `meta.json`), a summary text box filled when a run ends. Space key = Confirm, `q` or closing the window quits. Auto-loads `calibration.json` if present. A daemon worker thread loops: read frame, mirror, `controller.handle_frame`, store the latest `ViewState` under a lock; the window polls it with `after(15, ...)`. An exception in the worker is shown in the status line and stops the worker, the window stays open. Closing during an experiment calls `stop_experiment()` before exit.
- Scenario JSON starters: `two-bottles-20cm` (targets `bottle (left)`, `bottle (right)`, repeated 3 times, 6 s each, setup text "two bottles 20 cm apart, about 1 m from the camera"), `two-bottles-5cm` (same with 5 cm), `three-objects` (targets given as classes, e.g. `book`, `cup`, `bottle`, 6 s each).

- [ ] **Step 1: Write the three scenario files** and check them with `uv run python -c "from gaze.scenarios import list_scenarios; print([s.name for s in list_scenarios()])"`. Expected: three names.
- [ ] **Step 2: Implement `gui.py`** (no automated test: needs camera and a display). Keep the file under about 200 lines and the Tkinter code free of logic that belongs in `Controller`.
- [ ] **Step 3: Import check:** `uv run python -c "import gaze.gui"` and `uv run python -m gaze.gui --help`. Expected: no error.
- [ ] **Step 4: README:** replace the Calibrate/Run sections with the GUI workflow (keep the CLI tools as a short note).
- [ ] **Step 5: Manual check (author, needs the webcam):** open the window, calibrate with 3 objects over 2 rounds, run `two-bottles-20cm`, check that `runs/<...>/frames.csv` and `meta.json` exist and the summary is shown; close the window mid-run and check the run folder is complete.
- [ ] **Step 6: Commit.**
