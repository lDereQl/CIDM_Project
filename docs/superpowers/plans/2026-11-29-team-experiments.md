# Team Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline) or superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Teammates can install the project, run a guided experiment pack, and export one zip; the author can aggregate all zips.

**Architecture:** New small modules (`models`, `doctor`, `packs`, `export`, `aggregate`), pack mode added to `Controller` (a queue of scenarios with a setup/wait state), GUI buttons on top, docs and CI.

**Tech Stack:** as before; GitHub Actions for CI.

**Spec:** `docs/superpowers/specs/2026-11-29-team-experiments-design.md`

## Global Constraints

- English everywhere, no `CLAUDE.md` in this repo, no Claude attribution in commits (check each message).
- Nothing may depend on the author's machine: no absolute paths, no macOS-only calls.
- Runs and exports contain numbers and labels only, never images.
- Logic stays in testable modules; the window only forwards button presses.

## Review Focus

- First run without the face model or without internet: clear message, no traceback (Task 1).
- Camera cannot be opened on Windows: both backends tried, one clear message (Task 1).
- Pack refers to a scenario that does not exist: rejected naming the pack and scenario (Task 2).
- Participant id with spaces or slashes: safe in file names (Task 3/4).
- Pack aborted halfway: finished runs are kept, current run marked incomplete (Task 3).
- Export with no runs, or runs from two participants in one folder (Task 4).
- Aggregate on a corrupt zip or a run without `meta.json`: skipped with a message (Task 4).

---

### Task 1: Models, camera backends, doctor

**Files:** Create `src/gaze/models.py`, `src/gaze/doctor.py`, `tests/test_models_doctor.py`; Modify `src/gaze/face.py` (default model path), `src/gaze/camera.py`, `scripts/fetch_models.py`.

**Interfaces:**
- Produces: `face_model_path(downloader=urllib.request.urlretrieve) -> str` — returns `<project>/models/face_landmarker.task`, downloading it when missing; on download failure raises `RuntimeError("Could not download ... check your internet connection ...")`. `Check(name: str, ok: bool, detail: str)` dataclass; `check_import(module: str) -> Check`; `format_report(checks: list[Check]) -> str` (one line per check, `OK`/`FAIL`, and a final line saying whether everything passed); `run_checks() -> list[Check]` (python version >= 3.12, imports mediapipe/ultralytics/cv2/tkinter/PIL/numpy, face model, camera opens and its resolution); `python -m gaze.doctor` prints the report and exits non-zero on failure. `open_camera` tries the default backend, then `cv2.CAP_DSHOW` when `sys.platform == "win32"`.
- [ ] **Step 1: Write failing tests:** `test_face_model_path_downloads_when_missing` (fake downloader writes a file; second call does not call it again; use a `tmp_path` models dir via a parameter `models_dir`), `test_download_failure_gives_clear_error`, `test_check_import_ok_and_missing`, `test_format_report_lists_every_check_and_verdict`.
- [ ] **Step 2: Run** `uv run pytest tests/test_models_doctor.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `FaceTracker` default model path comes from `face_model_path()`; `scripts/fetch_models.py` calls it.
- [ ] **Step 4: Run** the new tests and the whole suite. Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 2: Scenario parameters, packs, starter content

**Files:** Modify `src/gaze/scenarios.py`; Create `src/gaze/packs.py`, `packs/standard.json`, new scenarios in `scenarios/`, `tests/test_packs.py`; extend `tests/test_scenarios.py`.

**Interfaces:**
- `Scenario` gets `params: dict` (default `{}`) from the optional JSON field `params` (must be an object of strings/numbers).
- `Pack(name: str, description: str, scenarios: list[Scenario])`; `load_pack(path: str, available: dict[str, Scenario]) -> Pack` (JSON `{"name", "description", "scenarios": [names]}`; `ValueError` naming the pack file and the missing scenario); `scan_packs(directory: str, available) -> tuple[list[Pack], list[str]]`.
- New files: `scenarios/two-bottles-10cm.json`, `two-bottles-20cm-far.json`, `two-bottles-20cm-dim.json`; add `params` (`spacing_cm`, `distance_cm`, `lighting`) to all scenario files; `packs/standard.json` in the order from the spec.
- [ ] **Step 1: Write failing tests:** params loaded and validated, `test_load_pack_resolves_names_in_order`, `test_pack_with_unknown_scenario_names_pack_and_scenario`, `test_scan_packs_skips_invalid`, and a test that the real `packs/standard.json` loads against the real `scenarios/` directory.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** and write the JSON files. **Step 4: Run** the whole suite. Expected: PASS. **Step 5: Commit.**

### Task 3: Pack mode in the Controller

**Files:** Modify `src/gaze/controller.py`; extend `tests/test_controller.py`.

**Interfaces:**
- `Controller.start_pack(pack: Pack, participant: str) -> None` — requires sandbox mode and a calibration (`ValueError("calibrate first")`), and a non-empty participant (`ValueError`). Mode `"setup"` waits for `press_space()`; the instruction shows the next scenario's name, description, setup text and "press Space when ready". Space starts that scenario as an experiment (reusing `start_experiment`) with meta `{"participant": ..., "pack": name, "params": scenario.params}`; when it finishes the controller returns to `"setup"` for the next scenario, and after the last one to sandbox with status "Pack finished. Press Export results.". `ViewState.summary` is still set when each scenario ends. `stop_experiment()` / `cancel()` abort the pack (current run saved with `completed: false`, finished runs kept). Participant ids are sanitised for file names with `safe_name(text) -> str` (letters, digits, `_-`; others become `_`; empty becomes `"anonymous"`).
- [ ] **Step 1: Write failing tests** (fake pipeline, fake clock): `test_pack_refused_without_calibration_or_participant`, `test_pack_runs_scenarios_in_order_with_setup_waits` (two tiny scenarios: setup state, Space, run, setup state, Space, run, sandbox; two run folders; `meta.json` has participant, pack, params), `test_abort_pack_keeps_finished_runs_and_marks_current_incomplete`, `test_safe_name`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run** the whole suite. Expected: PASS. **Step 5: Commit.**

### Task 4: Export and aggregate

**Files:** Create `src/gaze/export.py`, `src/gaze/aggregate.py`, `tests/test_export_aggregate.py`.

**Interfaces:**
- `export_results(runs_dir: str, calibration_path: str | None, out_dir: str, participant: str, now=datetime.now) -> Path` — writes `<out_dir>/results-<safe participant>-<YYYYmmdd-HHMMSS>.zip` containing every run folder (`frames.csv`, `meta.json`), the calibration file when it exists, and `system.json` (platform, Python, library versions). Raises `ValueError("no runs to export")` when there are none.
- `aggregate(paths: list[str]) -> tuple[list[dict], list[str]]` — each path is a zip or a folder with run folders; returns one row per completed run (`participant, scenario, pack, spacing_cm, distance_cm, lighting, hit_rate, hit_rate_class, frames_scored, no_face_frames, calib_train_px, calib_loo_px, source`) plus messages for skipped items (corrupt zip, run without `meta.json`). `python -m gaze.aggregate <paths...> --out summary.csv` writes the CSV and prints mean hit rate per scenario.
- [ ] **Step 1: Write failing tests:** export contents, name, no-runs error; aggregate of an exported zip and of a folder, a corrupt zip and a run without meta reported but not fatal, incomplete runs excluded.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run** the whole suite. Expected: PASS. **Step 5: Commit.**

### Task 5: Window integration

**Files:** Modify `src/gaze/gui.py`.

- [ ] **Step 1: Add controls:** participant id entry; "Experiment pack" dropdown (`packs/`) with "Start pack"; "Export results" button (writes into `exports/`, shows the path in the status line, and offers the folder); show setup instructions from the `"setup"` mode; skipped pack/scenario file messages in the status line.
- [ ] **Step 2: Smoke test** with the fake camera script (window builds, a one-scenario pack runs, export writes a zip). **Step 3: Run** the whole suite. **Step 4: Commit.**

### Task 6: Instructions and CI

**Files:** Create `docs/PARTICIPANT_GUIDE.md`, `docs/OWNER_CHECKLIST.md`, `.github/workflows/tests.yml`; Modify `README.md`.

- [ ] **Step 1: `PARTICIPANT_GUIDE.md`:** what the experiment is, what to prepare (2 bottles, ruler, a book and a cup, 20 minutes), install for Windows/macOS/Linux, `doctor`, the pack step by step, export and where to send the zip, troubleshooting (camera permission, camera busy, Center Stage/Portrait effects off, slow fps).
- [ ] **Step 2: `OWNER_CHECKLIST.md`:** steps before sharing the repository (merge, remove personal files, create the remote, check CI, test with one teammate), and how to aggregate the zips.
- [ ] **Step 3: CI workflow:** matrix ubuntu, windows, macos; install uv, `uv sync`, fetch the face model, `uv run pytest`; on ubuntu install `libgl1` first.
- [ ] **Step 4: README** points to the guides. **Step 5: Run** the whole suite and `uv run python -m gaze.doctor`. **Step 6: Commit.**
