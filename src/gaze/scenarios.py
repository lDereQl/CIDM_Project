"""Experiment scenarios (JSON files) and the runner that follows them in time and scores frames."""
import json
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Step:
    target: str  # displayed label to look at, e.g. "bottle (left)"
    duration_s: float


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    setup: str
    settle_s: float  # first seconds of every step are logged but not scored
    steps: list[Step]


def load_scenario(path: str) -> Scenario:
    """Read a scenario JSON file; raises ValueError (naming the file) when it is invalid."""
    name_of_file = Path(path).name
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as err:
        raise ValueError(f"{name_of_file}: not valid JSON ({err})") from err
    if not isinstance(data, dict) or not data.get("name"):
        raise ValueError(f"{name_of_file}: missing 'name'")
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError(f"{name_of_file}: 'steps' must be a non-empty list")
    steps = []
    for i, raw in enumerate(raw_steps):
        target, duration = raw.get("target"), raw.get("duration_s")
        if not target:
            raise ValueError(f"{name_of_file}: step {i} has no 'target'")
        if not isinstance(duration, (int, float)) or duration <= 0:
            raise ValueError(f"{name_of_file}: step {i} needs a positive 'duration_s'")
        steps.append(Step(str(target), float(duration)))
    return Scenario(
        name=str(data["name"]),
        description=str(data.get("description", "")),
        setup=str(data.get("setup", "")),
        settle_s=float(data.get("settle_s", 1.0)),
        steps=steps,
    )


def list_scenarios(directory: str = "scenarios") -> list[Scenario]:
    """All scenarios in a folder, sorted by name. An invalid file raises ValueError."""
    return sorted((load_scenario(str(p)) for p in Path(directory).glob("*.json")), key=lambda s: s.name)


@dataclass(frozen=True)
class FrameScore:
    step_index: int  # -1 when the scenario is over
    target: str | None
    scored: bool  # past the settling time of its step
    hit: bool  # scored, face found, displayed label equals the target


class ExperimentRunner:
    def __init__(self, scenario: Scenario, clock=time.monotonic):
        self.scenario, self._clock = scenario, clock
        self._t0: float | None = None
        n = len(scenario.steps)
        self._frames = [0] * n  # scored frames with a face
        self._hits = [0] * n
        self._no_face = [0] * n

    def start(self) -> None:
        self._t0 = self._clock()

    def _locate(self) -> tuple[int, float]:
        """Index of the current step (-1 when over) and seconds since that step began."""
        elapsed = self._clock() - self._t0
        begin = 0.0
        for i, step in enumerate(self.scenario.steps):
            if elapsed < begin + step.duration_s:
                return i, elapsed - begin
            begin += step.duration_s
        return -1, 0.0

    @property
    def finished(self) -> bool:
        return self._t0 is not None and self._locate()[0] == -1

    @property
    def current_step_index(self) -> int:
        return self._locate()[0]

    @property
    def current_target(self) -> str | None:
        i = self._locate()[0]
        return self.scenario.steps[i].target if i >= 0 else None

    def tick(self, label: str | None, face_found: bool) -> FrameScore:
        """Score one frame (call once per frame while the experiment runs)."""
        i, in_step = self._locate()
        if i == -1:
            return FrameScore(-1, None, False, False)
        target = self.scenario.steps[i].target
        scored = in_step >= self.scenario.settle_s
        hit = scored and face_found and label == target
        if scored and face_found:
            self._frames[i] += 1
            self._hits[i] += int(hit)
        elif scored:
            self._no_face[i] += 1
        return FrameScore(i, target, scored, hit)

    @staticmethod
    def _rate(hits: int, frames: int) -> float | None:
        return hits / frames if frames else None

    def summary(self) -> dict:
        steps = [
            {
                "target": step.target,
                "frames_scored": self._frames[i],
                "hits": self._hits[i],
                "hit_rate": self._rate(self._hits[i], self._frames[i]),
                "no_face_frames": self._no_face[i],
            }
            for i, step in enumerate(self.scenario.steps)
        ]
        frames, hits = sum(self._frames), sum(self._hits)
        return {
            "scenario": self.scenario.name,
            "overall": {
                "frames_scored": frames,
                "hits": hits,
                "hit_rate": self._rate(hits, frames),
                "no_face_frames": sum(self._no_face),
            },
            "steps": steps,
        }
