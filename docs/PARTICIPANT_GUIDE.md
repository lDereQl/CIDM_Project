# Running the gaze experiments (participant guide)

Thank you for helping! You will run a guided set of short experiments on your own computer
(about **15-20 minutes**) and send one zip file back. The files contain only numbers and labels
(gaze coordinates, object names, timings). **No images or video are saved or sent.**

## What you need

- A laptop or PC with a webcam and internet for the first install. Supported: **Windows (64-bit Intel/AMD), Apple Silicon Macs (M1 or newer), Linux (x86-64 or ARM64)**.
  Not supported: Intel Macs and Windows-on-ARM laptops (a required library has no build for them).
- **Two similar bottles** (any bottles, e.g. water bottles), **a book**, **a cup**, **a ruler or tape measure**.
- A table in front of the computer, and about 20 minutes.

## 1. Install (once, about 5-10 minutes)

You need `git` and `uv` (uv installs the right Python for you).

Install uv:

- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

Linux only: install the system graphics libraries once: `sudo apt install libgl1 libegl1 libgles2 libglib2.0-0` (Debian/Ubuntu names).

Close and reopen the terminal, then:

```
git clone https://github.com/lDereQl/CIDM_Project.git
cd CIDM_Project
uv sync
uv run python -m gaze.doctor
```

`doctor` checks Python, packages, the models and your camera. It must end with **All checks passed.**
If a line says FAIL, read the message, fix it and run it again (see Troubleshooting).
The first run downloads about 100 MB of models.

## 2. Prepare the camera and the room

- **Turn off camera effects** (macOS: Control Centre > Video Effects: Center Stage, Portrait, Studio Light off;
  Windows: camera settings, background effects off). They zoom and move the image.
- Put the computer on a stable table. **Do not move the computer or the camera during the whole session.**
- Sit about **1 metre** from the camera, face fully visible, with normal room light (not backlit by a window).
- Bottles: put a label or a clear side towards the camera, so the program recognises them as bottles.

## 3. Start the program

```
uv run python -m gaze.gui
```

Allow camera access if the system asks. You should see yourself (mirrored) with green boxes around
recognised objects. Put a bottle, a book and a cup in view and check that each gets a green box.

## 4. Calibrate (about 3 minutes)

1. Put the bottle, the book and the cup on the table in view of the camera, about 20 cm apart. Press **Calibrate**.
2. Press **Space** to freeze the objects. Then, for each object the program highlights:
   look at it (only move your eyes and head naturally, not your body), and press **Space**. Keep looking at it for a second.
3. There are 3 rounds. **Move the objects to new places between rounds** (left, right, higher, lower).
4. At the end the window says `Calibrated: ...`. If it says it failed, press Calibrate and try again with objects further apart.

## 5. Run the experiment pack (about 10-15 minutes)

1. Type your name or id in the field **Your name or id**.
2. Press **Start pack**. (It only starts if you calibrated in *this* session; a calibration from earlier or from another person is not accepted.)
3. For each scenario the window tells you the setup (for example *"Two bottles 20 cm apart"*). Arrange it
   (**measure the distance with the ruler**), then press **Space**.
4. The window then says *"now look at: bottle (left)"* and so on. Look at the named object until it changes.
   Each scenario takes about 40 seconds. The first second of every target is not counted, so you have time to move your eyes.
5. Between scenarios you can rest. Press **Space** when you are ready for the next one.
6. When the window says **Pack finished**, press **Export results**. Keep the same name in the name field: only runs with that exact name go into the zip.

If something goes wrong, **Stop** ends the current run (finished runs are kept). You can start the pack again.

## 6. Send the results

Export creates a file like `exports/results-<yourname>-<date>.zip`; the full path is shown in the window.
**Send this zip file to the author** (<WHERE_TO_SEND>). Also tell the author in a short message:
your computer and camera (e.g. "Windows laptop, built-in webcam"), and anything unusual.

## Troubleshooting

- **doctor: camera FAIL** - allow camera access for the terminal/app (macOS: System Settings > Privacy & Security > Camera;
  Windows: Settings > Privacy > Camera), close Zoom/Teams/other apps that use the camera, try another camera with
  `uv run python -m gaze.gui --camera 1`.
- **doctor: face model / detector FAIL** - needs internet on the first run. Run `doctor` again.
- **Window is slow or choppy** - close other heavy programs, plug in the charger. Report the fps shown in the window to the author.
- **"no face" appears** - more light on your face, look at the screen, glasses without glare help.
- **A bottle has no green box** - turn it so the bottle shape is clear, move it slightly, or use another bottle.
- **Something else** - copy the text of the error and send it to the author.
