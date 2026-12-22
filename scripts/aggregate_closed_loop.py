#!/usr/bin/env python
"""aggregate_closed_loop.py - turn many closed-loop runs into one table.

Why this exists
---------------
A closed-loop run writes a summary.json. Reading 108 of them by hand is how
numbers get copied wrong. This script groups runs by configuration, collapses
the seeds, and computes the column that actually matters:

    oracle stopping margin  -  model stopping margin

The oracle has perfect perception. The model has the measured detector. The
difference is the cost of imperfect perception expressed in metres, which is what
connects "recall 0.49 beyond 25 m" to the braking argument.

Usage:
    .venv/bin/python scripts/aggregate_closed_loop.py
    .venv/bin/python scripts/aggregate_closed_loop.py --runs-root runs/<user>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.paths import run_dir  # noqa: E402

GROUP_KEYS = ("detector", "speed", "weather", "pedestrian", "fault")


def load_runs(runs_root: Path) -> tuple[list[dict], list[str]]:
    """Reads every closed-loop run under a per-user runs root.

    Two layouts exist: a single run writes ``closed_loop_*/summary.json``, while
    the batch runner writes ``batch_*/NNN_<slug>/summary.json``. Both are read.
    """
    candidates: list[Path] = []
    candidates.extend(sorted(runs_root.glob("closed_loop_*/summary.json")))
    candidates.extend(sorted(runs_root.glob("batch_*/*/summary.json")))

    summaries: list[dict] = []
    missing: list[str] = []
    for path in candidates:
        try:
            summaries.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            missing.append(path.parent.name)

    for directory in sorted(runs_root.glob("closed_loop_*")):
        if directory.is_dir() and not (directory / "summary.json").exists():
            missing.append(directory.name)
    for directory in sorted(runs_root.glob("batch_*/*")):
        if directory.is_dir() and not (directory / "summary.json").exists():
            missing.append(directory.name)
    return summaries, missing


def group(summaries: list[dict]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for summary in summaries:
        key = tuple(summary.get(name) for name in GROUP_KEYS)
        grouped[key].append(summary)
    return grouped


def _stat(values: list[float], how: str) -> float | None:
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    if how == "median":
        return round(statistics.median(clean), 2)
    if how == "min":
        return round(min(clean), 2)
    return None


def summarise(runs: list[dict]) -> dict:
    gaps = [run.get("min_gap_m") for run in runs]
    ttcs = [run.get("min_ttc_s") for run in runs]
    detections = [run.get("first_detection_gap_m") for run in runs]
    return {
        "runs": len(runs),
        "seeds": sorted({run.get("seed") for run in runs}),
        "median_min_gap_m": _stat(gaps, "median"),
        "min_min_gap_m": _stat(gaps, "min"),
        "median_min_ttc_s": _stat(ttcs, "median"),
        "min_min_ttc_s": _stat(ttcs, "min"),
        "collisions": sum(int(run.get("collisions") or 0) for run in runs),
        "braked_share": round(
            sum(1 for run in runs if run.get("braked")) / max(len(runs), 1), 2),
        "median_first_detection_gap_m": _stat(detections, "median"),
        "near_miss": sum(1 for run in runs if run.get("near_miss")),
        "outcomes": dict(sorted(
            {outcome: sum(1 for run in runs if run.get("outcome") == outcome)
             for outcome in {run.get("outcome") for run in runs}}.items())),
    }


def build_rows(summaries: list[dict]) -> list[dict]:
    rows = []
    for key, runs in sorted(group(summaries).items(), key=lambda item: str(item[0])):
        row = dict(zip(GROUP_KEYS, key))
        row.update(summarise(runs))
        rows.append(row)
    return rows


def add_oracle_gap(rows: list[dict]) -> list[dict]:
    """Adds oracle minus model stopping margin, where both arms exist."""
    index = {(row["detector"], row["speed"], row["weather"], row["pedestrian"],
              row["fault"]): row
             for row in rows}
    for row in rows:
        key = ("oracle", row["speed"], row["weather"], row["pedestrian"],
               row["fault"])
        oracle = index.get(key)
        model = index.get(("model",) + key[1:])
        if oracle is None or model is None:
            row["oracle_minus_model_m"] = None
            continue
        if oracle["median_min_gap_m"] is None or model["median_min_gap_m"] is None:
            row["oracle_minus_model_m"] = None
            continue
        row["oracle_minus_model_m"] = round(
            oracle["median_min_gap_m"] - model["median_min_gap_m"], 2)
    return rows


def build_markdown(rows: list[dict], missing: list[str]) -> str:
    lines = ["# Closed-loop summary", ""]
    if missing:
        lines.append("Runs without a readable summary.json (not counted):")
        for name in missing:
            lines.append(f"- `{name}`")
        lines.append("")

    lines.append("| detector | speed | weather | pedestrian | fault | runs | "
                 "median min gap (m) | min gap (m) | median TTC (s) | "
                 "collisions | braked | near miss | oracle - model (m) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def cell(value):
        return "n/a" if value is None else str(value)

    for row in rows:
        lines.append(
            f"| {row['detector']} | {row['speed']} | {row['weather']} | "
            f"{row['pedestrian']} | {row['fault']} | {row['runs']} | "
            f"{cell(row['median_min_gap_m'])} | {cell(row['min_min_gap_m'])} | "
            f"{cell(row['median_min_ttc_s'])} | {row['collisions']} | "
            f"{row['braked_share']} | {row['near_miss']} | "
            f"{cell(row['oracle_minus_model_m'])} |")
    lines.append("")
    lines.append("`oracle - model` is the drop in median stopping margin caused by "
                 "using the real detector instead of perfect perception. It is "
                 "computed only where both arms exist for the same configuration.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate closed-loop runs")
    parser.add_argument("--runs-root", default=None,
                        help="defaults to runs/<user>")
    args = parser.parse_args(argv)

    runs_root = Path(args.runs_root) if args.runs_root else Path("runs") / _user()
    if not runs_root.is_dir():
        raise SystemExit(f"runs root not found: {runs_root}")

    summaries, missing = load_runs(runs_root)
    if not summaries:
        raise SystemExit(f"no readable closed_loop_* runs under {runs_root}")

    rows = add_oracle_gap(build_rows(summaries))
    out_dir = run_dir("closed_loop")
    (out_dir / "summary.json").write_text(json.dumps(
        {"rows": rows, "missing": missing}, indent=2))
    (out_dir / "summary.md").write_text(build_markdown(rows, missing))

    print(build_markdown(rows, missing))
    print(f"written to {out_dir.resolve()}")
    return 0


def _user() -> str:
    from carla_utils.paths import user_name
    return user_name()


if __name__ == "__main__":
    sys.exit(main())
