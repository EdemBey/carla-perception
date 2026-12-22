#!/usr/bin/env python
"""analyse_decisions.py - replay closed-loop decision logs offline.

Why this exists
---------------
A claim is currently printed in the report: the low-speed collisions are caused
by a proportional brake that is too weak. That was inferred from one log, not
measured. The decision logs for every run are already on disk, so the controller
can be interrogated without touching the simulator.

The hypothesis under test
-------------------------
The policy brakes when

    required_decel = v^2 / (2 * (distance - v * reaction_time))

exceeds the nominal deceleration, and applies `required_decel / max_decel` as the
brake command. As the vehicle slows, required_decel FALLS. If the applied brake
is too weak to actually stop it, the ego decelerates a little, the requirement
falls further, the policy stays in caution, and the vehicle creeps to contact
without ever entering the emergency state. If the replay shows caution held all
the way in with a falling requirement, the defect is structural, not a
calibration error.

Usage:
    .venv/bin/python scripts/analyse_decisions.py --runs-root runs/edem
    .venv/bin/python scripts/analyse_decisions.py --runs-root runs/edem --speed 5
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.paths import run_dir  # noqa: E402

REQUIRED_RE = re.compile(r"need\s+([0-9.]+)\s*m/s2")
STATES = ("normal", "caution", "emergency", "stopped")


def parse_required_decel(reason: str) -> float | None:
    match = REQUIRED_RE.search(reason or "")
    return float(match.group(1)) if match else None


def summarise_decisions(rows: list[dict]) -> dict:
    """State shares and the closest approach in each state."""
    total = len(rows)
    if total == 0:
        return {"rows": 0}

    # A car rolling under the hold brake is logged as emergency since the hold
    # label follows the standstill speed; older logs called it hold.
    counts = Counter(
        "hold" if (row.get("state") == "emergency"
                   and (row.get("reason") or "").startswith("hold:"))
        else row.get("state", "") for row in rows)
    shares = {state: round(counts.get(state, 0) / total, 3) for state in STATES}

    def min_distance(state: str) -> float | None:
        values = []
        for row in rows:
            if row.get("state") != state:
                continue
            raw = row.get("distance_m")
            if raw in (None, ""):
                continue
            try:
                values.append(float(raw))
            except ValueError:
                continue
        return round(min(values), 2) if values else None

    requirements = [parse_required_decel(row.get("reason", "")) for row in rows]
    requirements = [value for value in requirements if value is not None]

    return {
        "rows": total,
        "shares": shares,
        "min_distance_normal_m": min_distance("normal"),
        "min_distance_caution_m": min_distance("caution"),
        "emergency_reached": counts.get("emergency", 0) > 0,
        "min_required_decel_mps2": min(requirements) if requirements else None,
        "max_required_decel_mps2": max(requirements) if requirements else None,
        "brake_max": _max_brake(rows),
    }


def _max_brake(rows: list[dict]) -> float | None:
    values = []
    for row in rows:
        raw = row.get("brake")
        if raw in (None, ""):
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return round(max(values), 3) if values else None


def load_runs(runs_root: Path, speed: float | None = None) -> tuple[list[dict], list[str]]:
    """Reads every decisions.csv under the two run layouts."""
    candidates: list[Path] = []
    candidates.extend(sorted(runs_root.glob("closed_loop_*/decisions.csv")))
    candidates.extend(sorted(runs_root.glob("batch_*/*/decisions.csv")))

    runs: list[dict] = []
    missing: list[str] = []
    for path in candidates:
        scenario_path = path.parent / "scenario.json"
        scenario = {}
        if scenario_path.exists():
            try:
                scenario = json.loads(scenario_path.read_text())
            except json.JSONDecodeError:
                scenario = {}
        if speed is not None and scenario.get("speed") != speed:
            continue
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        entry = {
            "run": path.parent.name,
            "detector": scenario.get("detector", "?"),
            "speed": scenario.get("speed"),
            "weather": scenario.get("weather", "?"),
            "pedestrian": scenario.get("pedestrian", "?"),
            "outcome": _outcome(path.parent),
        }
        entry.update(summarise_decisions(rows))
        runs.append(entry)

    for directory in sorted(runs_root.glob("closed_loop_*")):
        if directory.is_dir() and not (directory / "decisions.csv").exists():
            missing.append(directory.name)
    for directory in sorted(runs_root.glob("batch_*/*")):
        if directory.is_dir() and not (directory / "decisions.csv").exists():
            missing.append(directory.name)
    return runs, missing


def _outcome(directory: Path) -> str:
    path = directory / "summary.json"
    if not path.exists():
        return "unknown"
    try:
        return json.loads(path.read_text()).get("outcome", "unknown")
    except json.JSONDecodeError:
        return "unknown"


def build_markdown(runs: list[dict], missing: list[str]) -> str:
    lines = ["# Decision-log replay", ""]
    if missing:
        lines.append("Runs without a decisions.csv (not analysed):")
        for name in missing:
            lines.append(f"- `{name}`")
        lines.append("")

    lines.append("| detector | speed | weather | pedestrian | outcome | rows | "
                 "normal | caution | emergency | min dist normal (m) | "
                 "min dist caution (m) | max brake |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def cell(value):
        return "n/a" if value is None else str(value)

    for run in sorted(runs, key=lambda r: (r["speed"] or 0, r["detector"], r["weather"])):
        shares = run.get("shares", {})
        lines.append(
            f"| {run['detector']} | {run['speed']} | {run['weather']} | "
            f"{run['pedestrian']} | {run['outcome']} | {run['rows']} | "
            f"{shares.get('normal', 0)} | {shares.get('caution', 0)} | "
            f"{shares.get('emergency', 0)} | "
            f"{cell(run.get('min_distance_normal_m'))} | "
            f"{cell(run.get('min_distance_caution_m'))} | "
            f"{cell(run.get('brake_max'))} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay closed-loop decision logs")
    parser.add_argument("--runs-root", default=None, help="defaults to runs/<user>")
    parser.add_argument("--speed", type=float, default=None,
                        help="only runs at this target speed")
    args = parser.parse_args(argv)

    runs_root = Path(args.runs_root) if args.runs_root else Path("runs") / _user()
    if not runs_root.is_dir():
        raise SystemExit(f"runs root not found: {runs_root}")

    runs, missing = load_runs(runs_root, args.speed)
    if not runs:
        raise SystemExit(f"no decision logs under {runs_root}")

    out_dir = run_dir("decisions")
    (out_dir / "replay.json").write_text(json.dumps(
        {"runs": runs, "missing": missing}, indent=2))
    (out_dir / "replay.md").write_text(build_markdown(runs, missing))

    print(build_markdown(runs, missing))
    print(f"written to {out_dir.resolve()}")
    return 0


def _user() -> str:
    from carla_utils.paths import user_name
    return user_name()


if __name__ == "__main__":
    sys.exit(main())
