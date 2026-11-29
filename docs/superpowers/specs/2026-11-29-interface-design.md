# Interface, Sandbox and Experiment Runner: Design Addendum

Date: 2026-11-29. Extends `2026-11-29-gaze-attention-design.md` (phase 2, after the core pipeline).

## Intent

One desktop window for everything: a sandbox for the demo, calibration, and a runner that
carries out experiment scenarios and records as much data as possible by itself. The author
presses buttons, never edits code, to run an experiment.

## What the author asked for (their words, 2026-11-29)

- A simple interface with buttons.
- Choose a scenario for each experiment and for the demo (sandbox).
- Calibration also available from the interface.
- In experiments, track as much useful data as possible autonomously.

## Goals

- Modes: Sandbox (free live demo), Calibrate, Experiment (pick a scenario, run it, see a summary).
- Calibration from the window, with the same quality checks as the command-line tool
  (at least 3 objects per round, at least 5 different target positions, retries, leave-one-out error).
- Scenarios are small JSON files in `scenarios/`: a name, a description, and a list of steps
  (target label such as "bottle (left)", duration in seconds). Adding a scenario needs no code.
- During an experiment the window shows "now look at: <target>", advances by time, and logs
  every frame; at the end it shows a summary (hit rate per step and overall).
- Each experiment run writes a folder `runs/<timestamp>-<scenario>/` with
  `frames.csv` (per frame) and `meta.json` (per run). Per frame: timestamp, frame index,
  scenario step and announced target, whether the frame counts for scoring, face found, the
  4 gaze features, raw and smoothed gaze point, all detections (label, confidence, box),
  selected object before and after the stability filter, hit or miss, processing latency, fps.
  Per run: scenario and parameters, calibration file and its errors, model names and versions,
  camera resolution, date and time, and free-text notes typed by the author.
- The core code stays testable without a camera: the pipeline and both state machines
  (calibration, experiment) take their inputs as plain data.

## Non-goals

- No web UI, no remote control, no multi-person support.
- No automatic plots in the window. Analysis of the CSV files happens in the report notebook later.
- No change to the gaze method itself.

## Anti-goals

- A window that freezes while the camera or models run, or that only works with the mouse hidden
  behind a long setup. The video must stay smooth enough to look live.
- Silently scoring frames that the author could not have been looking at the target
  (the first second after each step starts is logged but not scored, see Claude's calls).

## Claude's calls (not yet agreed by the author)

- Toolkit: Tkinter and Pillow (both already available), video processing in a background thread.
- Scoring: a frame counts as a hit when the displayed label equals the step's target label.
  The first 1.0 s of every step is a settling time: logged, flagged `scored=0`, not counted.
- Summary: hit rate = hits / scored frames with a face found; also report the share of frames
  with no face, and the per-step hit rates.
- Scenario starter set: `two-bottles-20cm`, `two-bottles-5cm`, `three-objects` (each only a
  sequence of targets and durations; distances are described in the JSON `setup` text, the
  author arranges the objects and notes the real distance).
- The command-line tools (`gaze.live`, `gaze.calibrate`) stay, built on the same pipeline.

## Left to the builder

Window layout, colours, keyboard shortcuts, exact JSON field names beyond those listed,
and the thread-to-window handoff.
