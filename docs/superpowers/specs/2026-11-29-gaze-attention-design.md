# Gaze and Object-of-Attention Prototype: Design

Date: 2026-11-29
Course: P170M109 Computational Intelligence and Decision Making, Engineering Project, Topic 1.

## Intent

Build a live prototype that tracks where a person is looking and names the real-world
object that the gaze lands on. It is the system prototype for the group report and the
in-class demo (deadline and demo on the same day, unofficially Monday 2026-12-14).

Topic wording: "System for determining the direction of human attention and objects of
interest - tracking human gaze, determining the direction of attention, and identifying
the objects upon which attention is focused."

The author (Maksym Demkiv) builds it alone, on a MacBook, using only the built-in webcam.

## What the audience sees (demo)

The author sits about 1 m from the webcam. Several real objects (for example two bottles,
a book, a phone) are on the desk or held in hands, all visible in the same frame as the
face. The live video shows:

- the detected objects with boxes and class labels;
- the gaze direction drawn from the eyes as a ray or arrow;
- the object the gaze lands on highlighted, with a label such as
  "attention: bottle (left)".

Two objects of the same class (two bottles) are told apart by position, not by class.

## Goals

- Run live on the MacBook (target: smooth enough to look real-time; exact fps is measured
  later, not fixed now).
- Estimate gaze direction from the face in the webcam image.
- Detect objects in the same frame and decide which one the gaze points at.
- Show the result on screen as described above.
- A short calibration step (the user looks at a few known points) to reduce gaze error.
- Be structured so that experiments can be run later by a script, with the gaze-to-object
  decision logged per frame.

## Non-goals

- No second camera. The Pixel 6 phone as a scene camera is a possible later extra only
  if the Mac-only version works and time remains. Do not design around it now, but keep
  the object-selection step separate from the camera input so it could be added.
- No multi-person tracking. One person in the frame.
- No cloud services, no model training from scratch. Use existing pretrained models.
- Experiments are not designed yet (decision by the author: build first, test whether it
  works, then arrange experiments).

## Anti-goals (would be a failure even if it technically runs)

- Code the author cannot explain line by line. The author must defend it in class, so
  prefer simple, readable code over clever code.
- Pretending accuracy it does not have. Limits (webcam gaze error, close objects confused)
  must be visible and reportable, not hidden by tuning to one lucky demo.
- A demo that only works with one fixed setup that cannot be reproduced.

## Constraints

- Hardware: MacBook (Apple Silicon assumed, to be checked), built-in webcam, macOS.
- Language: Python (the course uses Python).
- Time: about two weeks, one person, report and demo included.
- Work language is English: code, comments, file names, commits.
- No `CLAUDE.md` in this repo (author's decision). Commits must not carry any
  Co-Authored-By Claude line.

## Decided by the author

- Mac only, built-in webcam, real objects in the same frame as the face.
- The author builds everything alone.
- Build the system first, experiments later.
- Report uses the same `ktu-report` framework as the lab reports, with sections adapted
  to the task (problem, market analysis, architecture, experiments, strengths and
  limitations, conclusions, reflection). Done after the system works.

## Claude's calls (not yet agreed by the author, to be checked)

- Gaze from MediaPipe face and iris landmarks, converted to a 3D gaze direction.
- Objects from a pretrained YOLO model (COCO classes include bottle, book, cell phone, cup).
- Selection rule: project the gaze ray into the image and pick the object box it hits,
  or the nearest one within a tolerance.
- Optional bonus: a dot showing where on the screen the user looks.
- Candidate experiments for later (author asked for ideas): selection accuracy, spacing
  between objects, calibration on/off, distance and lighting, comparison with a simple
  baseline, fps.

## More of Claude's calls (added after the builder check, not yet agreed by the author)

- Ground truth: during a test the author announces the target ("now the left bottle") and
  a script logs, per frame, the announced target, the selected object and the gaze data.
  A selection is correct when the selected object is the announced one.
- Calibration: the user looks at a few known positions in the area where the objects
  stand (not only dots on the laptop screen), pressing a key for each. The mapping is fitted
  from these samples. Redone at the start of each demo or test session.
- "Works" for this first version means: with two objects of the same class about 20 cm
  apart at about 1 m, the right one is selected in most frames. The exact bar is set after
  the first live test, together with the author.
- Schedule: have a working end-to-end prototype within the first week, so that either
  possible date (2026-12-07 or 2026-12-14) is survivable. Experiments and report follow.
- The laptop screen is not a selectable target. The optional screen-gaze dot is only a bonus.
- The demo runs on the author's own MacBook, in class. Lighting and camera placement
  affect the error, so calibration is done on the spot.
- The course task is group work, but the author builds the prototype alone (their decision).
  Whether the report's reflection section mentions this is for the author to decide later.

## Left to the builder

- Project layout, module split, dependency versions, and the exact calibration procedure.
- How to map the 3D gaze direction to a position in the image (the geometry needs an
  assumption about depth; choose a simple, explainable one).
- Smoothing of the gaze signal and the switching rule between objects.
- Per-frame logging format.

## Open points

- Deadline is unofficial and unconfirmed (about 2026-12-14).
- Who checks the report is not known yet; ask before building it.
