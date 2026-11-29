"""Window app: python -m gaze.gui [--camera 0] [--runs runs] [--calibration calibration.json]

A worker thread reads the camera and runs the Controller; the window only draws the latest
ViewState and forwards button presses. All logic lives in Controller and the state machines.
"""
import argparse
import platform
import threading
import tkinter as tk
from importlib.metadata import version
from pathlib import Path
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from gaze.camera import open_camera
from gaze.controller import Controller, ViewState
from gaze.detection import ObjectDetector
from gaze.face import FaceTracker
from gaze.overlay import draw_frame
from gaze.pipeline import Pipeline
from gaze.export import export_results
from gaze.packs import scan_packs
from gaze.scenarios import scan_scenarios

MAX_VIEW_WIDTH = 960


class FocusButton(ttk.Button):
    """A ttk button that never keeps keyboard focus: otherwise Space would press it again."""

    def __init__(self, master, command=None, **kw):
        def run():
            if command:
                command()
            master.winfo_toplevel().focus_set()

        super().__init__(master, command=run, takefocus=False, **kw)


def _pct(rate) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"


def format_summary(summary: dict) -> str:
    o = summary["overall"]
    lines = [
        f"Scenario: {summary['scenario']}",
        f"Overall: {_pct(o['hit_rate'])} ({o['hits']} hits / {o['frames_scored']} scored frames), "
        f"no-face frames: {o['no_face_frames']}",
        f"Class only (ignores left/right label flicker): {_pct(o.get('hit_rate_class'))}",
    ]
    for i, s in enumerate(summary["steps"], 1):
        lines.append(
            f"  {i}. {s['target']}: {_pct(s['hit_rate'])} ({s['hits']} / {s['frames_scored']}), "
            f"no face: {s['no_face_frames']}"
        )
    return "\n".join(lines)


class App:
    def __init__(
        self, root: tk.Tk, controller: Controller, cap, face: FaceTracker, scenarios_dir: str,
        packs_dir: str = "packs", exports_dir: str = "exports",
    ):
        self.root, self.controller, self.cap, self.face = root, controller, cap, face
        self.exports_dir = exports_dir
        found, skipped = scan_scenarios(scenarios_dir)
        self.scenarios = {s.name: s for s in found}
        packs, pack_errors = scan_packs(packs_dir, self.scenarios)
        self.packs = {p.name: p for p in packs}
        skipped = skipped + pack_errors
        self._view: ViewState | None = None
        self._error: str | None = None
        self._flash: str | None = "Skipped scenario files: " + "; ".join(skipped) if skipped else None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._photo = None
        self._summaries: list[dict] = []  # filled by the worker, emptied by the window: none lost, none repeated
        self._build()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()
        self.root.after(15, self._poll)

    # ---- layout ----
    def _build(self) -> None:
        self.root.title("Gaze and object of attention")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<space>", self._on_space)
        self.root.bind("q", lambda e: self.close() if not isinstance(self.root.focus_get(), tk.Entry) else None)
        left = ttk.Frame(self.root)
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(self.root, padding=8)
        right.grid(row=0, column=1, sticky="ns")
        self.video = tk.Label(left)
        self.video.pack()
        self.instruction = ttk.Label(left, text="", font=("Helvetica", 18, "bold"), wraplength=900)
        self.instruction.pack(fill="x", padx=8, pady=4)
        self.status = ttk.Label(left, text="", wraplength=900)
        self.status.pack(fill="x", padx=8, pady=(0, 8))

        ttk.Label(right, text="Calibration", font=("Helvetica", 12, "bold")).pack(anchor="w")
        FocusButton(right, text="Calibrate", command=lambda: self._call(self.controller.start_calibration)).pack(fill="x")
        FocusButton(right, text="Confirm (Space)", command=self.controller.press_space).pack(fill="x")
        FocusButton(right, text="Cancel", command=self.controller.cancel).pack(fill="x")
        ttk.Separator(right).pack(fill="x", pady=8)
        ttk.Label(right, text="Experiment pack (guided)", font=("Helvetica", 12, "bold")).pack(anchor="w")
        ttk.Label(right, text="Your name or id").pack(anchor="w")
        self.participant = tk.Entry(right)
        self.participant.pack(fill="x")
        self.participant.bind("<Return>", lambda e: self.root.focus_set())
        self.pack_var = tk.StringVar(value=next(iter(self.packs), ""))
        ttk.Combobox(right, textvariable=self.pack_var, values=list(self.packs), state="readonly").pack(fill="x", pady=2)
        FocusButton(right, text="Start pack", command=self._start_pack).pack(fill="x")
        FocusButton(right, text="Export results", command=self._export).pack(fill="x", pady=(2, 0))
        ttk.Separator(right).pack(fill="x", pady=8)
        ttk.Label(right, text="Single experiment", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.scenario_var = tk.StringVar(value=next(iter(self.scenarios), ""))
        box = ttk.Combobox(right, textvariable=self.scenario_var, values=list(self.scenarios), state="readonly")
        box.pack(fill="x")
        box.bind("<<ComboboxSelected>>", lambda e: self._show_scenario())
        self.scenario_text = ttk.Label(right, text="", wraplength=260, justify="left")
        self.scenario_text.pack(fill="x", pady=4)
        ttk.Label(right, text="Notes (distances, lighting ...)").pack(anchor="w")
        self.notes = tk.Entry(right)
        self.notes.pack(fill="x")
        self.notes.bind("<Return>", lambda e: self.root.focus_set())
        FocusButton(right, text="Start experiment", command=self._start_experiment).pack(fill="x", pady=(6, 0))
        FocusButton(right, text="Stop", command=self.controller.stop_experiment).pack(fill="x")
        ttk.Separator(right).pack(fill="x", pady=8)
        ttk.Label(right, text="Summary", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.summary = tk.Text(right, width=38, height=10, state="disabled", wrap="word")
        self.summary.pack(fill="both", expand=True)
        self._show_scenario()

    def _show_scenario(self) -> None:
        sc = self.scenarios.get(self.scenario_var.get())
        self.scenario_text.config(text=f"{sc.description}\nSetup: {sc.setup}" if sc else "No scenarios found.")

    # ---- actions ----
    def _call(self, fn, *args) -> None:
        try:
            fn(*args)
            self._flash = None
        except ValueError as err:
            self._flash = str(err)

    def _start_pack(self) -> None:
        pack = self.packs.get(self.pack_var.get())
        if pack is None:
            self._flash = "No pack found in the packs folder."
            return
        self._set_summary("")
        self.root.focus_set()  # so that Space confirms instead of typing into the name field
        self._call(self.controller.start_pack, pack, self.participant.get())

    def _export(self) -> None:
        try:
            path = export_results(
                self.controller.runs_dir, self.controller.calibration_path, self.exports_dir, self.participant.get() or "anonymous"
            )
            self._flash = f"Results saved: {path.resolve()}  (send this file to the author)"
        except (ValueError, OSError) as err:
            self._flash = f"Export failed: {err}"

    def _start_experiment(self) -> None:
        sc = self.scenarios.get(self.scenario_var.get())
        if sc is None:
            self._flash = "No scenario selected."
            return
        self._set_summary("")
        self.root.focus_set()
        self._call(self.controller.start_experiment, sc, self.notes.get())

    def _on_space(self, event) -> None:
        if not isinstance(self.root.focus_get(), tk.Entry):
            self.controller.press_space()

    def _set_summary(self, text: str) -> None:
        self.summary.config(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", text)
        self.summary.config(state="disabled")

    def _add_summary(self, text: str) -> None:
        self.summary.config(state="normal")
        self.summary.insert("end", text + "\n\n")
        self.summary.see("end")
        self.summary.config(state="disabled")

    # ---- worker thread and drawing ----
    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    raise RuntimeError("camera stopped delivering frames")
                view = self.controller.handle_frame(cv2.flip(frame, 1))  # mirror once, here
                with self._lock:
                    self._view = view
                    if view.summary:
                        self._summaries.append(view.summary)
        except Exception as err:  # shown in the window, which stays usable
            with self._lock:
                self._error = f"Processing stopped: {err}"

    def _poll(self) -> None:
        with self._lock:
            view, error = self._view, self._error
            summaries, self._summaries = self._summaries, []
        for summary in summaries:
            self._add_summary(format_summary(summary))
        if view is not None:
            r = view.result
            img = draw_frame(r.frame, r.detections, r.gaze, r.target, r.label, r.fps, r.face_found)
            if img.shape[1] > MAX_VIEW_WIDTH:
                scale = MAX_VIEW_WIDTH / img.shape[1]
                img = cv2.resize(img, None, fx=scale, fy=scale)
            self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            self.video.config(image=self._photo)
            self.instruction.config(text=view.instruction)
            self.status.config(text=error or self._flash or view.status)
        elif error:
            self.status.config(text=error)
        if not self._stop.is_set():
            self.root.after(15, self._poll)

    def close(self) -> None:
        self._stop.set()
        self._worker.join(timeout=2.0)
        self.controller.stop_experiment()  # finishes the run files if one is active
        self.cap.release()
        self.face.close()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gaze and object-of-attention window app")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--calibration", default="calibration.json")
    parser.add_argument("--scenarios", default="scenarios")
    parser.add_argument("--packs", default="packs")
    parser.add_argument("--exports", default="exports")
    args = parser.parse_args()

    try:
        cap = open_camera(args.camera)
    except RuntimeError as err:
        raise SystemExit(f"Cannot start: {err}")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        face, detector = FaceTracker(), ObjectDetector()
    except Exception as err:
        cap.release()
        raise SystemExit(f"Cannot start: {err}\nRun 'uv run python -m gaze.doctor' to see what is missing.")
    meta = {
        "camera_index": args.camera,
        "camera_resolution": [width, height],
        "models": {"face": "face_landmarker.task", "detector": "yolo11n.pt"},
        "versions": {
            "python": platform.python_version(),
            "mediapipe": version("mediapipe"),
            "ultralytics": version("ultralytics"),
            "opencv": cv2.__version__,
        },
    }
    controller = Controller(Pipeline(face, detector), runs_dir=args.runs, calibration_path=args.calibration, meta=meta)
    if Path(args.calibration).exists():
        controller.load_calibration(args.calibration)
    root = tk.Tk()
    App(root, controller, cap, face, args.scenarios, args.packs, args.exports)
    root.mainloop()


if __name__ == "__main__":
    main()
