#!/usr/bin/env python
"""Aggregate the fixed closed-loop campaign and estimate the detection range.

The campaign is written as small chunks (``<cell>/chunk0..3``) because CARLA
segfaults every few dozen runs. This walks all of them, so it can be run while
the campaign is still in flight and re-run when it finishes.

Two outputs:

* a per-cell table: n, stops, pedestrian contacts, scenery collisions, median
  bumper gap, median lateral clearance;
* a per-weather detection range for the model arm: the second-lowest
  ``first_detection_gap_m`` among standing-pedestrian runs. With n runs the
  second order statistic is a distribution-free lower bound on the range at
  which the detector still finds the pedestrian. It is deliberately
  conservative: the run that saw the pedestrian latest is the one that decides
  which speed is safe.

R90 is quoted together with the speed envelope it allows:
``v = -a*t + sqrt((a*t)^2 + 2*a*room)``, ``room = R - camera_to_bumper - standoff``.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

CAMERA_TO_BUMPER_M = 0.9
STANDOFF_M = 4.0
REACTION_S = 0.21


def v_safe(range_m: float, decel: float) -> float:
    room = range_m - CAMERA_TO_BUMPER_M - STANDOFF_M
    if room <= 0.0:
        return 0.0
    reaction = decel * REACTION_S
    return -reaction + math.sqrt(reaction * reaction + 2.0 * decel * room)


def load(root: Path) -> list[dict]:
    runs = []
    for path in sorted(root.rglob("summary.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("error"):
            continue
        record["_path"] = str(path)
        runs.append(record)
    return runs


def second_lowest(values: list[float]) -> float | None:
    values = sorted(values)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return values[1]


def cell_key(run: dict) -> tuple:
    return (
        run.get("detector"),
        run.get("weather"),
        float(run.get("speed", 0.0)),
        run.get("pedestrian"),
    )


def summarise_cell(runs: list[dict]) -> dict:
    gaps = [r["min_bumper_gap_m"] for r in runs if r.get("min_bumper_gap_m") is not None]
    lateral = [r["min_lateral_gap_m"] for r in runs if r.get("min_lateral_gap_m") is not None]
    det = [r["first_detection_gap_m"] for r in runs if r.get("first_detection_gap_m") is not None]
    return {
        "runs": len(runs),
        "stopped": sum(1 for r in runs if r.get("stopped")),
        "pedestrian_contacts": sum(1 for r in runs if r.get("pedestrian_contacts")),
        "collisions": sum(1 for r in runs if r.get("collisions")),
        "speed_reached": sum(1 for r in runs if r.get("speed_reached")),
        "median_bumper_gap_m": statistics.median(gaps) if gaps else None,
        "median_lateral_gap_m": statistics.median(lateral) if lateral else None,
        "median_first_detection_m": statistics.median(det) if det else None,
        "r90_second_lowest_m": second_lowest(det),
        "median_max_speed_mps": statistics.median(
            [r.get("max_speed_mps", 0.0) for r in runs]
        ) if runs else None,
    }


def fmt(value, digits=2, suffix=""):
    if value is None:
        return "--"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path("runs/stud-edem/ca_fixed2")
    out_dir = Path(argv[2]) if len(argv) > 2 else root / "_analysis"
    runs = load(root)
    if not runs:
        print(f"no runs under {root}")
        return 1

    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        groups.setdefault(cell_key(run), []).append(run)

    cells = []
    for key in sorted(groups, key=lambda k: (str(k[0]), str(k[1]), k[2], str(k[3]))):
        detector, weather, speed, pedestrian = key
        cells.append({
            "detector": detector,
            "weather": weather,
            "speed": speed,
            "pedestrian": pedestrian,
            **summarise_cell(groups[key]),
        })

    # Detection range by weather, model arm, standing pedestrian only. Crossing
    # walkers start on the pavement, so their first detection is not an in-lane
    # range and would bias R90 downwards for the wrong reason.
    by_weather: dict[str, list[float]] = {}
    for run in runs:
        if run.get("detector") != "model" or run.get("pedestrian") != "standing":
            continue
        value = run.get("first_detection_gap_m")
        if value is not None:
            by_weather.setdefault(run.get("weather", "?"), []).append(value)

    r90 = {}
    for weather, values in sorted(by_weather.items()):
        values.sort()
        r90[weather] = {
            "n": len(values),
            "median_m": statistics.median(values),
            "p10_m": values[max(0, int(0.10 * len(values)) - 1)],
            "second_lowest_m": second_lowest(values),
            "v_safe_a2_mps": v_safe(second_lowest(values), 2.0),
            "v_safe_a4_mps": v_safe(second_lowest(values), 4.0),
            "v_safe_a6_mps": v_safe(second_lowest(values), 6.0),
        }

    # The same statistic for "any upright object" (pedestrian, cyclist or
    # motorcycle). This is what a class-agnostic braking policy can act on; the
    # class-correct range is a claim about recognition, not about stopping.
    by_object: dict[str, list[float]] = {}
    for run in runs:
        if run.get("detector") != "model" or run.get("pedestrian") != "standing":
            continue
        value = run.get("first_object_gap_m")
        if value is not None:
            by_object.setdefault(run.get("weather", "?"), []).append(value)

    r90_object = {}
    for weather, values in sorted(by_object.items()):
        values.sort()
        r90_object[weather] = {
            "n": len(values),
            "median_m": statistics.median(values),
            "p10_m": values[max(0, int(0.10 * len(values)) - 1)],
            "second_lowest_m": second_lowest(values),
            "v_safe_a2_mps": v_safe(second_lowest(values), 2.0),
            "v_safe_a4_mps": v_safe(second_lowest(values), 4.0),
            "v_safe_a6_mps": v_safe(second_lowest(values), 6.0),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cells.json").write_text(json.dumps(cells, indent=2))
    (out_dir / "r90.json").write_text(json.dumps(r90, indent=2))
    (out_dir / "r90_object.json").write_text(json.dumps(r90_object, indent=2))

    lines = [
        "# Fixed closed-loop campaign",
        "",
        f"Summarised from `{root}`.",
        "",
        "## Cells",
        "",
        "| arm | weather | v (m/s) | ped | n | stopped | ped contacts | collisions | "
        "median bumper gap (m) | median lateral (m) | median detection (m) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        lines.append(
            f"| {c['detector']} | {c['weather']} | {c['speed']:g} | {c['pedestrian']} | "
            f"{c['runs']} | {c['stopped']} | {c['pedestrian_contacts']} | {c['collisions']} | "
            f"{fmt(c['median_bumper_gap_m'])} | {fmt(c['median_lateral_gap_m'])} | "
            f"{fmt(c['median_first_detection_m'], 1)} |"
        )
    lines += [
        "",
        "## Class-correct detection range (model, standing pedestrian)",
        "",
        "R90 is the second-lowest first detection among all standing runs of that weather.",
        "",
        "| weather | n | median (m) | p10 (m) | R90 (m) | v_safe a=2 | a=4 | a=6 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for weather, row in r90.items():
        lines.append(
            f"| {weather} | {row['n']} | {row['median_m']:.1f} | {row['p10_m']:.1f} | "
            f"{row['second_lowest_m']:.1f} | {row['v_safe_a2_mps']:.1f} | "
            f"{row['v_safe_a4_mps']:.1f} | {row['v_safe_a6_mps']:.1f} |"
        )
    lines += [
        "",
        "## Object detection range (any of pedestrian, cyclist, motorcycle)",
        "",
        "This is the range a class-agnostic braking policy can act on.",
        "",
        "| weather | n | median (m) | p10 (m) | R90 (m) | v_safe a=2 | a=4 | a=6 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for weather, row in r90_object.items():
        lines.append(
            f"| {weather} | {row['n']} | {row['median_m']:.1f} | {row['p10_m']:.1f} | "
            f"{row['second_lowest_m']:.1f} | {row['v_safe_a2_mps']:.1f} | "
            f"{row['v_safe_a4_mps']:.1f} | {row['v_safe_a6_mps']:.1f} |"
        )
    lines += [
        "",
        "`v_safe` uses `room = R90 - 0.9 - 4.0` and a reaction time of 0.21 s.",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
