"""Writes one experiment run to disk: frames.csv (one row per frame) and meta.json."""
import csv
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from gaze.pipeline import FrameResult
from gaze.scenarios import FrameScore

COLUMNS = [
    "timestamp", "frame_idx", "step_index", "announced_target", "scored", "hit", "hit_class", "face_found",
    "yaw", "pitch", "eye_h", "eye_v", "gaze_raw_x", "gaze_raw_y", "gaze_x", "gaze_y",
    "candidate_label", "selected_label", "sel_x1", "sel_y1", "sel_x2", "sel_y2",
    "detections_json", "latency_ms", "fps",
]


def safe_name(text: str) -> str:
    """Text made safe for a file name: letters, digits, '_' and '-' only; empty becomes "anonymous"."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_") or "anonymous"


def _pair(point) -> list:
    return list(point) if point is not None else ["", ""]


class RunRecorder:
    def __init__(self, base_dir: str, scenario_name: str, meta: dict, now=datetime.now):
        self._now = now
        self._started = now()
        self.path = Path(base_dir) / f"{self._started:%Y%m%d-%H%M%S}-{scenario_name}"
        self.path.mkdir(parents=True, exist_ok=True)
        self._meta = dict(meta)
        self._frames = 0
        self._write_meta(finished=None, completed=False, notes=self._meta.get("notes", ""), summary=None)
        self._file = open(self.path / "frames.csv", "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)

    def log_frame(self, result: FrameResult, score: FrameScore | None, frame_idx: int) -> None:
        f = result.features
        feat = list(f) if f is not None else ["", "", "", ""]
        box = list(result.target.box) if result.target is not None else ["", "", "", ""]
        scored = ["", "", ""] if score is None else [score.step_index, score.target or "", int(score.scored)]
        hit = ["", ""] if score is None else [int(score.hit), int(score.hit_class)]
        dets = json.dumps([{"label": d.label, "conf": d.conf, "box": list(d.box)} for d in result.detections])
        self._writer.writerow(
            [time.time(), frame_idx, scored[0], scored[1], scored[2], *hit, int(result.face_found), *feat,
             *_pair(result.gaze_raw), *_pair(result.gaze), result.candidate_label or "", result.label or "",
             *box, dets, result.latency_ms, result.fps]
        )
        self._file.flush()  # a crash must not lose rows
        self._frames += 1

    def _write_meta(self, finished, completed, notes, summary) -> None:
        meta = {
            **self._meta,
            "started": self._started.isoformat(),
            "finished": finished,
            "completed": completed,
            "notes": notes,
            "summary": summary,
            "frames_logged": self._frames,
        }
        tmp = self.path / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        os.replace(tmp, self.path / "meta.json")  # atomic: never a half-written meta.json

    def finish(self, summary: dict | None, notes: str = "", completed: bool = True) -> None:
        self._file.close()
        self._write_meta(self._now().isoformat(), completed, notes, summary)
