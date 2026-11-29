"""Owns the modes (sandbox, calibrating, experiment). Called by the worker thread (handle_frame)
and by the window (buttons); one lock protects the state. No Tkinter, no camera in here."""
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np

from gaze.calib_session import CalibrationSession
from gaze.calibration import GazeMapper
from gaze.pipeline import FrameResult
from gaze.packs import Pack
from gaze.recorder import RunRecorder, safe_name  # noqa: F401  (safe_name is re-exported)
from gaze.scenarios import ExperimentRunner, Scenario


@dataclass(frozen=True)
class ViewState:
    result: FrameResult
    mode: str  # sandbox | calibrating | setup | experiment
    instruction: str  # big text for the user
    status: str  # small message line
    summary: dict | None  # set once, on the frame an experiment ends


class Controller:
    def __init__(self, pipeline, runs_dir="runs", calibration_path="calibration.json", meta=None, clock=time.monotonic):
        self.pipeline, self.runs_dir, self.calibration_path = pipeline, runs_dir, calibration_path
        self._meta, self._clock = dict(meta or {}), clock
        self._lock = threading.Lock()
        self.mode = "sandbox"
        self._status = "Sandbox: look at objects. Calibrate first if you have not."
        self._session: CalibrationSession | None = None
        self._runner: ExperimentRunner | None = None
        self._recorder: RunRecorder | None = None
        self._notes = ""
        self._calib_errors: dict | None = None
        self.calibrated_in_session = False  # a pack needs a calibration made in this very session
        self._frame_idx = 0
        self._pack: Pack | None = None
        self._pack_queue: list[Scenario] = []
        self._participant = ""

    # ---- called from the window ----
    def load_calibration(self, path: str) -> None:
        with self._lock:
            self.pipeline.set_mapper(GazeMapper.load(path))
            self._calib_errors = GazeMapper.load_meta(path) or None
            self.calibration_path = path
            self._status = f"Loaded calibration {path}"

    def start_calibration(self) -> None:
        with self._lock:
            self._require_sandbox()
            self._session, self.mode = CalibrationSession(), "calibrating"

    def press_space(self) -> None:
        with self._lock:
            if self.mode == "calibrating":
                self._session.press_space()
            elif self.mode == "setup":
                scenario = self._pack_queue.pop(0)
                position = len(self._pack.scenarios) - len(self._pack_queue)
                extra = {
                    "participant": self._participant,
                    "pack": self._pack.name,
                    "pack_position": position,
                    "params": scenario.params,
                }
                self._begin_experiment(scenario, f"pack {self._pack.name} ({position}/{len(self._pack.scenarios)})", extra)

    def cancel(self) -> None:
        with self._lock:
            if self.mode == "calibrating":
                self.mode, self._session = "sandbox", None
                self._status = "Calibration cancelled, previous calibration kept."
            elif self.mode == "setup":
                self._abort_pack()
                self.mode, self._status = "sandbox", "Pack stopped. Finished runs are kept."

    def start_experiment(self, scenario: Scenario, notes: str = "") -> None:
        with self._lock:
            self._require_sandbox()
            if self.pipeline.mapper is None:
                raise ValueError("calibrate first")
            self._begin_experiment(scenario, notes, {})

    def start_pack(self, pack: Pack, participant: str) -> None:
        """Run the scenarios of a pack one after another, waiting for Space before each."""
        with self._lock:
            self._require_sandbox()
            if self.pipeline.mapper is None:
                raise ValueError("calibrate first")
            if not self.calibrated_in_session:
                raise ValueError(
                    "calibrate first: a pack needs a calibration made in this session "
                    "(a calibration loaded from an earlier session may belong to someone else)"
                )
            if not participant.strip():
                raise ValueError("enter a participant name or id first")
            self._pack, self._pack_queue, self._participant = pack, list(pack.scenarios), participant.strip()
            self.mode = "setup"
            self._status = f"Pack '{pack.name}': {len(pack.scenarios)} scenarios."

    def stop_experiment(self) -> None:
        """Stop the running experiment (partial run kept) and abort the rest of a pack."""
        with self._lock:
            if self.mode == "experiment":
                self._abort_pack()
                self._end_experiment(completed=False)
                self._status = f"Stopped. Partial run saved to {self._last_path}"
            elif self.mode == "setup":
                self._abort_pack()
                self.mode, self._status = "sandbox", "Pack stopped. Finished runs are kept."

    # ---- called from the worker thread ----
    def handle_frame(self, frame_bgr: np.ndarray) -> ViewState:
        result = self.pipeline.process(frame_bgr)  # slow part, outside the lock
        with self._lock:
            summary, instruction = None, ""
            if self.mode == "setup":
                instruction = self._setup_text()
            if self.mode == "calibrating":
                self._session.feed(result)
                instruction = self._session.instruction
                if self._session.state in ("done", "failed"):
                    self._finish_calibration()
                    instruction = ""
            elif self.mode == "experiment":
                score = self._runner.tick(result.label, result.face_found)
                if score.step_index == -1:
                    summary = self._runner.summary()
                    self._end_experiment(completed=True)
                    self._after_finished_experiment()
                    if self.mode == "setup":
                        instruction = self._setup_text()
                else:
                    self._recorder.log_frame(result, score, self._frame_idx)
                    self._frame_idx += 1
                    instruction = f"now look at: {score.target}" + ("" if score.scored else "  (settling)")
            return ViewState(result, self.mode, instruction, self._status, summary)

    # ---- internals (lock held) ----
    def _require_sandbox(self) -> None:
        if self.mode != "sandbox":
            raise ValueError(f"cannot start: {self.mode} is running")

    def _finish_calibration(self) -> None:
        session = self._session
        if session.state == "done":
            self._calib_errors = {
                "train_px": session.train_error,
                "leave_one_out_px": session.loo_error,
                "samples": session.n_samples,
                "created": datetime.now().isoformat(timespec="seconds"),
            }
            session.mapper.save(self.calibration_path, meta=self._calib_errors)
            self.pipeline.set_mapper(session.mapper)
            self.calibrated_in_session = True
        self._status = session.message
        self.mode, self._session = "sandbox", None

    def _begin_experiment(self, scenario: Scenario, notes: str, extra_meta: dict) -> None:
        self.pipeline.reset()
        meta = {
            **self._meta,
            **extra_meta,
            "scenario": asdict(scenario),
            "calibration_path": self.calibration_path,
            "calibration_errors": self._calib_errors,
            "notes": notes,
        }
        self._recorder = RunRecorder(self.runs_dir, scenario.name, meta)
        self._runner = ExperimentRunner(scenario, clock=self._clock)
        self._runner.start()
        self._notes, self._frame_idx, self.mode = notes, 0, "experiment"

    def _setup_text(self) -> str:
        scenario = self._pack_queue[0]
        position = len(self._pack.scenarios) - len(self._pack_queue) + 1
        return (
            f"Next ({position}/{len(self._pack.scenarios)}): {scenario.name}. {scenario.description}\n"
            f"Setup: {scenario.setup}\nPress Space when ready."
        )

    def _after_finished_experiment(self) -> None:
        """Next pack step (wait for Space) or back to sandbox."""
        if self._pack is None:
            self._status = f"Experiment finished. Saved to {self._last_path}"
        elif self._pack_queue:
            self.mode = "setup"
            self._status = f"Run saved to {self._last_path}"
        else:
            self._status = "Pack finished. Press Export results and send the zip file."
            self._pack = None

    def _abort_pack(self) -> None:
        self._pack, self._pack_queue = None, []

    def _end_experiment(self, completed: bool) -> None:
        self._last_path = self._recorder.path
        self._recorder.finish(self._runner.summary(), notes=self._notes, completed=completed)
        self.mode, self._runner, self._recorder = "sandbox", None, None
