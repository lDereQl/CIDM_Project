"""One zip with everything a participant sends back: runs, calibration, system info."""
import json
import platform
import zipfile
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from gaze.recorder import safe_name


def system_info() -> dict:
    libs = {}
    for name in ("mediapipe", "ultralytics", "opencv-python", "numpy"):
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            libs[name] = "unknown"
    return {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(), "libraries": libs}


def export_results(runs_dir: str, calibration_path: str | None, out_dir: str, participant: str, now=datetime.now) -> Path:
    """Zip every run folder (frames.csv, meta.json), the calibration file and system.json."""
    wanted = participant.strip()
    run_folders, found = [], set()
    for folder in sorted(Path(runs_dir).glob("*")):
        meta_file = folder / "meta.json"
        if not meta_file.exists():
            continue
        try:
            who = json.loads(meta_file.read_text(encoding="utf-8")).get("participant", "")
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
            continue
        found.add(who)
        if who == wanted:
            run_folders.append(folder)
    if not run_folders:
        names = ", ".join(sorted(f"'{n}'" for n in found if n)) or "none"
        raise ValueError(
            f"no runs for participant '{wanted}' in {runs_dir} (participants found: {names}). "
            "Type exactly the name you used when you started the pack."
        )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"results-{safe_name(participant)}-{now():%Y%m%d-%H%M%S}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in run_folders:
            for file in sorted(folder.iterdir()):
                if file.is_file():
                    zf.write(file, f"runs/{folder.name}/{file.name}")
        if calibration_path and Path(calibration_path).is_file():
            zf.write(calibration_path, "calibration.json")
        zf.writestr("system.json", json.dumps(system_info(), indent=2))
    return out
