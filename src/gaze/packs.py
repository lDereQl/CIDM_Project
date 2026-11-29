"""Experiment packs: an ordered list of scenarios that one participant runs in one sitting."""
import json
from dataclasses import dataclass
from pathlib import Path

from gaze.scenarios import NAME_RE, Scenario


@dataclass(frozen=True)
class Pack:
    name: str
    description: str
    scenarios: list[Scenario]


def load_pack(path: str, available: dict[str, Scenario]) -> Pack:
    """Read a pack JSON file; raises ValueError (naming the file) when it is invalid."""
    file = Path(path).name
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as err:
        raise ValueError(f"{file}: not valid JSON ({err})") from err
    if not isinstance(data, dict) or not isinstance(data.get("name"), str) or not data["name"]:
        raise ValueError(f"{file}: missing 'name'")
    if not NAME_RE.fullmatch(data["name"]) or ".." in data["name"]:
        raise ValueError(f"{file}: 'name' may only use letters, digits, '_', '-' and '.'")
    names = data.get("scenarios")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{file}: 'scenarios' must be a non-empty list of scenario names")
    missing = [n for n in names if n not in available]
    if missing:
        raise ValueError(f"{file}: unknown scenario '{missing[0]}'")
    return Pack(data["name"], str(data.get("description", "")), [available[n] for n in names])


def scan_packs(directory: str, available: dict[str, Scenario]) -> tuple[list[Pack], list[str]]:
    """Valid packs sorted by name, plus one message per skipped file."""
    packs, errors = {}, []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            pack = load_pack(str(path), available)
        except ValueError as err:
            errors.append(str(err))
            continue
        if pack.name in packs:
            errors.append(f"{path.name}: duplicate pack name '{pack.name}'")
            continue
        packs[pack.name] = pack
    return sorted(packs.values(), key=lambda p: p.name), errors
