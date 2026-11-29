"""Author-side tool: python -m gaze.aggregate <zips or folders...> --out summary.csv"""
import argparse
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

COLUMNS = [
    "participant", "scenario", "pack", "spacing_cm", "distance_cm", "lighting", "hit_rate", "hit_rate_class",
    "frames_scored", "no_face_frames", "calib_train_px", "calib_loo_px", "source",
]


def _row(meta: dict, source: str) -> dict:
    overall = (meta.get("summary") or {}).get("overall", {})
    params = meta.get("params") or {}
    calib = meta.get("calibration_errors") or {}
    return {
        "participant": meta.get("participant", ""), "scenario": meta["scenario"]["name"], "pack": meta.get("pack", ""),
        "spacing_cm": params.get("spacing_cm", ""), "distance_cm": params.get("distance_cm", ""),
        "lighting": params.get("lighting", ""), "hit_rate": overall.get("hit_rate"),
        "hit_rate_class": overall.get("hit_rate_class"), "frames_scored": overall.get("frames_scored"),
        "no_face_frames": overall.get("no_face_frames"), "calib_train_px": calib.get("train_px"),
        "calib_loo_px": calib.get("leave_one_out_px"), "source": source,
    }


def _handle(run_name: str, meta_text: str | None, source: str, rows: list, messages: list) -> None:
    if meta_text is None:
        messages.append(f"{source}: run {run_name} has no meta.json, skipped")
        return
    try:
        meta = json.loads(meta_text)
        row = _row(meta, f"{source}:{run_name}")
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        messages.append(f"{source}: run {run_name} has an unreadable meta.json ({err}), skipped")
        return
    if not meta.get("completed"):
        messages.append(f"{source}: run {run_name} ({row['scenario']}) is incomplete, skipped")
        return
    rows.append(row)


def aggregate(paths: list[str]) -> tuple[list[dict], list[str]]:
    """One row per completed run found in the zips/folders, plus messages about everything skipped."""
    rows: list[dict] = []
    messages: list[str] = []
    for path in paths:
        p = Path(path)
        if p.is_file():
            try:
                with zipfile.ZipFile(p) as zf:
                    names = set(zf.namelist())
                    for frames in sorted(n for n in names if n.endswith("/frames.csv")):
                        folder = frames.rsplit("/", 1)[0]
                        text = zf.read(folder + "/meta.json").decode() if folder + "/meta.json" in names else None
                        _handle(folder.rsplit("/", 1)[-1], text, p.name, rows, messages)
            except zipfile.BadZipFile:
                messages.append(f"{p.name}: not a valid zip file, skipped")
        elif p.is_dir():
            for frames in sorted(p.rglob("frames.csv")):
                meta = frames.parent / "meta.json"
                _handle(frames.parent.name, meta.read_text() if meta.exists() else None, p.name, rows, messages)
        else:
            messages.append(f"{path}: not found")
    return rows, messages


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise experiment zips from teammates")
    parser.add_argument("paths", nargs="+", help="zip files or folders with run folders")
    parser.add_argument("--out", default="summary.csv")
    args = parser.parse_args()
    rows, messages = aggregate(args.paths)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for m in messages:
        print("note:", m)
    by_scenario = defaultdict(list)
    for r in rows:
        if r["hit_rate"] is not None:
            by_scenario[r["scenario"]].append(r["hit_rate"])
    print(f"{len(rows)} runs -> {args.out}")
    for name, rates in sorted(by_scenario.items()):
        print(f"  {name}: mean hit rate {sum(rates) / len(rates) * 100:.1f}% over {len(rates)} runs")


if __name__ == "__main__":
    main()
