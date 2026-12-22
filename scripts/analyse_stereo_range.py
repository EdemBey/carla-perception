"""Ranging accuracy of jobs/stereo_cam.sh block A.

Per weather x walker x range source, the ratio walker_est_m / walker_true_m
from every decisions.csv, by true-range band: n frames, median, p10, p90 and
the share above 1.0 (range overestimated), plus the stereo fallback share of
the cell (all detection boxes, from the run summaries).

Filters out stationary/hold frames for the primary moving pre-stop table so
standing holds do not dilute the 0-12 m moving accuracy, and reports a
separate summary for stationary hold frames (speed <= 0.05 m/s).

Usage:
    python scripts/analyse_stereo_range.py [runs/<user>/stereo_cam/range]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

BANDS = ((0.0, 12.0), (12.0, 25.0), (25.0, 40.0), (40.0, float("inf")))


def _split_frames(decisions: Path) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return (moving_pre_stop_pairs, stationary_hold_pairs) as (true_m, ratio)."""
    with decisions.open() as handle:
        rows = list(csv.DictReader(handle))

    # In standing-walker ranging runs, -d(walker_true_m)/dt equals ego speed.
    wt_rows = [(i, float(r["sim_time_s"]), float(r["walker_true_m"]))
               for i, r in enumerate(rows) if r["walker_true_m"]]
    speeds: dict[int, float] = {}
    for k in range(1, len(wt_rows)):
        _, t0, x0 = wt_rows[k - 1]
        i1, t1, x1 = wt_rows[k]
        if t1 > t0:
            v = (x0 - x1) / (t1 - t0)
            speeds[i1] = v
            if k == 1:
                speeds[wt_rows[0][0]] = v

    moving: list[tuple[float, float]] = []
    stationary: list[tuple[float, float]] = []
    stopped_seen = False
    for i, r in enumerate(rows):
        if r["state"] in ("hold", "stopped"):
            stopped_seen = True
        if not r["walker_ratio"]:
            continue
        pair = (float(r["walker_true_m"]), float(r["walker_ratio"]))
        v = speeds.get(i)
        if not stopped_seen and not r["reason"].startswith("hold:"):
            if v is None or v > 0.5:
                moving.append(pair)
        elif stopped_seen and (v is None or abs(v) <= 0.05):
            stationary.append(pair)
    return moving, stationary


def _print_band_row(cell_name: str, band: str, ratios: np.ndarray,
                    fallback: str | None = None) -> None:
    suffix = f" | {fallback}" if fallback is not None else ""
    if not len(ratios):
        val = "-" if fallback is None else "-"
        print(f"{cell_name} | {band} | 0 | - | - | - | -{suffix}")
        return
    p10, median, p90 = np.percentile(ratios, (10, 50, 90))
    print(f"{cell_name} | {band} | {len(ratios)} | {median:.3f} | {p10:.3f} | "
          f"{p90:.3f} | {np.mean(ratios > 1.0):.2f}{suffix}")


def main(argv: list[str]) -> int:
    root = Path(argv[0] if argv else "runs/stud-edem/stereo_cam/range")
    cells = sorted(
        path for path in root.iterdir()
        if path.is_dir() and "_bug" not in path.name and "archive" not in path.name
        and not path.name.startswith(".")
    )

    stat_rows: list[tuple[str, np.ndarray]] = []
    print("=== Moving pre-stop frames (speed > 0.5 m/s, before hold/stopped) ===")
    print("cell | band | n | median | p10 | p90 | >1.0 | fallback")
    for cell in cells:
        moving_pairs: list[tuple[float, float]] = []
        stat_pairs: list[tuple[float, float]] = []
        boxes = fallbacks = 0
        for run in sorted(cell.glob("[0-9]*_*")):
            summary = run / "summary.json"
            if summary.exists():
                record = json.loads(summary.read_text())
                boxes += record.get("stereo_boxes") or 0
                fallbacks += record.get("stereo_fallbacks") or 0
            decisions = run / "decisions.csv"
            if not decisions.exists():
                continue
            mov, stat = _split_frames(decisions)
            moving_pairs.extend(mov)
            stat_pairs.extend(stat)
        fallback = f"{fallbacks / boxes:.3f}" if boxes else "-"
        for low, high in BANDS:
            ratios = np.array([ratio for true, ratio in moving_pairs if low <= true < high])
            band = f"{low:g}-{high:g}" if high != float("inf") else f"{low:g}+"
            _print_band_row(cell.name, band, ratios, fallback)
        stat_rows.append((cell.name, np.array([ratio for _, ratio in stat_pairs])))

    print("\n=== Stationary hold frames (hold/stopped, speed <= 0.05 m/s) ===")
    print("cell | band | n | median | p10 | p90 | >1.0")
    for cell_name, ratios in stat_rows:
        _print_band_row(cell_name, "hold", ratios)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
