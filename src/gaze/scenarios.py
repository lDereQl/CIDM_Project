"""Experiment scenarios (JSON files) and the runner that follows them in time and scores frames."""
import json
import re
import time
from dataclasses import dataclass, field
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
    params: dict = field(default_factory=dict)  # fixed conditions, e.g. spacing_cm; copied into meta.json


NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # becomes part of a folder name: no slashes, no ".."


def _base(label: str) -> str:
    """"bottle (left)" -> "bottle"."""
    return label.split(" (")[0]


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def load_scenario(path: str) -> Scenario:
    """Read a scenario JSON file; raises ValueError (naming the file) when it is invalid."""
    name_of_file = Path(path).name
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as err:
        raise ValueError(f"{name_of_file}: not valid JSON ({err})") from err
    if not isinstance(data, dict) or not data.get("name"):
        raise ValueError(f"{name_of_file}: missing 'name'")
    if not isinstance(data["name"], str) or not NAME_RE.fullmatch(data["name"]) or ".." in data["name"]:
        raise ValueError(f"{name_of_file}: 'name' may only use letters, digits, '_', '-' and '.'")
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError(f"{name_of_file}: 'steps' must be a non-empty list")
    steps = []
    for i, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            raise ValueError(f"{name_of_file}: step {i} must be an object with 'target' and 'duration_s'")
        target, duration = raw.get("target"), raw.get("duration_s")
        if not target or not isinstance(target, str):
            raise ValueError(f"{name_of_file}: step {i} has no 'target'")
        if not _is_number(duration) or duration <= 0:
            raise ValueError(f"{name_of_file}: step {i} needs a positive 'duration_s'")
        steps.append(Step(target, float(duration)))
    settle = data.get("settle_s", 1.0)
    if not _is_number(settle) or settle < 0:
        raise ValueError(f"{name_of_file}: 'settle_s' must be a number >= 0")
    if settle >= max(step.duration_s for step in steps):
        raise ValueError(f"{name_of_file}: 'settle_s' must be shorter than the longest step, or nothing is scored")
    params = data.get("params", {})
    if not isinstance(params, dict) or not all(
        isinstance(k, str) and (isinstance(v, str) or _is_number(v)) for k, v in params.items()
    ):
        raise ValueError(f"{name_of_file}: 'params' must be an object with text or number values")
    return Scenario(
        name=data["name"],
        description=str(data.get("description", "")),
        setup=str(data.get("setup", "")),
        settle_s=float(settle),
        steps=steps,
        params=params,
    )


def scan_scenarios(directory: str = "scenarios") -> tuple[list[Scenario], list[str]]:
    """Valid scenarios sorted by name, plus one message per skipped (invalid or duplicate) file."""
    found: dict[str, Scenario] = {}
    errors: list[str] = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            scenario = load_scenario(str(path))
        except ValueError as err:
            errors.append(str(err))
            continue
        if scenario.name in found:
            errors.append(f"{path.name}: duplicate scenario name '{scenario.name}'")
            continue
        found[scenario.name] = scenario
    return sorted(found.values(), key=lambda sc: sc.name), errors


def list_scenarios(directory: str = "scenarios") -> list[Scenario]:
    """Like scan_scenarios, but raises ValueError on the first problem."""
    scenarios, errors = scan_scenarios(directory)
    if errors:
        raise ValueError(errors[0])
    return scenarios


@dataclass(frozen=True)
class FrameScore:
    step_index: int  # -1 when the scenario is over
    target: str | None
    scored: bool  # past the settling time of its step
    hit: bool  # scored, face found, displayed label equals the target
    hit_class: bool = False  # same, but only the class must match ("bottle" for "bottle (left)")


class ExperimentRunner:
    def __init__(self, scenario: Scenario, clock=time.monotonic):
        self.scenario, self._clock = scenario, clock
        self._t0: float | None = None
        n = len(scenario.steps)
        self._frames = [0] * n  # scored frames with a face
        self._hits = [0] * n
        self._hits_class = [0] * n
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
        hit_class = scored and face_found and label is not None and _base(label) == _base(target)
        if scored and face_found:
            self._frames[i] += 1
            self._hits[i] += int(hit)
            self._hits_class[i] += int(hit_class)
        elif scored:
            self._no_face[i] += 1
        return FrameScore(i, target, scored, hit, hit_class)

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
                "hits_class": self._hits_class[i],
                "hit_rate_class": self._rate(self._hits_class[i], self._frames[i]),
                "no_face_frames": self._no_face[i],
            }
            for i, step in enumerate(self.scenario.steps)
        ]
        frames, hits, hits_class = sum(self._frames), sum(self._hits), sum(self._hits_class)
        return {
            "scenario": self.scenario.name,
            "overall": {
                "frames_scored": frames,
                "hits": hits,
                "hit_rate": self._rate(hits, frames),
                "hits_class": hits_class,
                "hit_rate_class": self._rate(hits_class, frames),
                "no_face_frames": sum(self._no_face),
            },
            "steps": steps,
        }
