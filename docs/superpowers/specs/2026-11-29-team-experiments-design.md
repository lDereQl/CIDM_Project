# Experiments run by teammates: Design Addendum

Date: 2026-11-29. Extends the core and interface designs.

## Intent

The author builds and polishes the system. Teammates (programmers, same level as the author,
probably on Windows, possibly Mac or Linux) run the experiments on their own computers and send
the results back; the author writes the report. Running an experiment must be easy, fast, simple
and comfortable: install, press buttons, send one file.

## What the author said (2026-11-29)

- Experiments are delegated to other team members who send results back.
- Teammates are programmers, but instructions are required.
- Multi-platform; most likely Windows, but not Windows-only.
- About 15-20 minutes per person is acceptable.
- The author wants instructions for what to do before giving others access to the repository.

## Goals

- Install in a few commands from written instructions for Windows, macOS and Linux, plus a
  `doctor` command that checks Python, packages, models, window toolkit and camera and says
  what is wrong in plain words.
- The face model downloads itself on first use (no separate manual step).
- A guided experiment pack in the window: the participant enters a name or id once, calibrates,
  then the app walks through a fixed list of scenarios. Before each scenario it shows the setup
  ("two bottles 20 cm apart, sit 1 m away") and waits for Space; then it runs, shows the result,
  and moves on. The pack takes about 15-20 minutes.
- Every scenario carries fixed parameters (`spacing_cm`, `distance_cm`, `lighting`) that are
  written into each run's `meta.json`, so nobody has to type them and runs stay comparable.
- One button, "Export results", writes a single zip (all runs, calibration, system info) the
  participant sends to the author.
- A script for the author that reads all received zips and writes one summary table (hit rate
  per participant and scenario, strict and class-only, calibration errors) as CSV.
- Automatic tests on Windows, macOS and Linux (GitHub Actions) so cross-platform breakage shows
  up before teammates meet it.

## Non-goals

- No packaged installers or standalone executables.
- No automatic upload of results; the participant sends the zip by hand.
- No new gaze method, no plots (analysis happens in the report notebook).

## Anti-goals

- Any step that only works on the author's Mac or needs the author's files.
- Results that cannot be compared between participants because setups differ silently.
- Sending images or video: runs contain only numbers and labels, never frames.

## Claude's calls (not yet agreed by the author)

- Standard pack, about 15-20 min: calibration, then `three-objects`, `two-bottles-20cm`,
  `two-bottles-10cm`, `two-bottles-5cm`, `two-bottles-20cm-far` (about 1.5 m from the camera),
  `two-bottles-20cm-dim` (dim room). Spacing is measured with a ruler.
- A pack is a JSON file in `packs/` listing scenario names in order.
- Participant id is free text, stored in every `meta.json`; the zip is named with it.
- Camera backend on Windows: try the default first, then DirectShow if the default fails.
- The operating system, Python and library versions go into `system.json` inside the zip.

## Left to the builder

Wording of the instructions, window layout of the new controls, zip layout details,
CSV column names of the summary table.
