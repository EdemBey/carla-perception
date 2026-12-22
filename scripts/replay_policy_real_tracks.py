#!/usr/bin/env python
"""replay_policy_real_tracks.py - braking-policy geometry replay on KITTI tracking.

For every pedestrian track in KITTI tracking that passes ahead of the ego
inside the driving corridor (longitudinal > 0, |lateral| <= 1.4 m), finds the
first corridor frame t0, computes the ego speed v from the recorded OXTS pose
difference, and compares the free distance D = longitudinal - 0.9 m against the
room required by the braking policy:

    required = v * 0.21 + v**2 / (2 * 6.0) + 4.0

Usage:
    python scripts/replay_policy_real_tracks.py \
        --root runs/stud-edem/kitti_tracking \
        --out runs/stud-edem/eval/real_tracks/policy_replay.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_real_tracks import load_sequence_labels  # noqa: E402

# KITTI locations are already camera-local per frame: x is right and z is forward.
CORRIDOR_HALF_WIDTH = 1.4
CAMERA_TO_BUMPER = 0.9
REACTION_TIME = 0.21
DESIGN_DECEL = 6.0
STANDOFF = 4.0
FRAME_DT = 0.1
EARTH_RADIUS = 6378137.0

SPEED_BANDS = [(0, 2), (2, 6), (6, 10), (10, 15), (15, None)]
DISTANCE_BANDS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, None)]


def load_ego_xy(oxts_path: Path) -> list[tuple[float, float]]:
    """Convert OXTS lat/lon rows into local Mercator (x, y) in metres."""
    rows = [[float(v) for v in line.split()] for line in oxts_path.read_text().splitlines() if line.strip()]
    if not rows:
        return []
    scale = math.cos(math.radians(rows[0][0]))
    return [
        (
            scale * EARTH_RADIUS * math.radians(r[1]),
            scale * EARTH_RADIUS * math.log(math.tan(math.radians(90.0 + r[0]) / 2.0)),
        )
        for r in rows
    ]


def ego_speed_from_poses(poses: list[tuple[float, float]], frame: int, dt: float = FRAME_DT) -> float:
    """Ego planar speed (m/s) at `frame` from finite difference of recorded poses."""
    if frame < 0 or frame >= len(poses) or len(poses) < 2:
        raise ValueError(f"No adjacent OXTS poses for frame {frame}")
    i = frame if frame else 1
    return math.hypot(poses[i][0] - poses[i - 1][0], poses[i][1] - poses[i - 1][1]) / dt


def required_distance(v: float) -> float:
    return v * REACTION_TIME + (v * v) / (2.0 * DESIGN_DECEL) + STANDOFF


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize(records: list[dict]) -> dict:
    if not records:
        return {"n": 0, "would_stop": 0, "stop_fraction": None, "margin_m": None}
    margins = sorted(r["margin"] for r in records)
    stops = sum(1 for r in records if r["would_stop"])
    return {
        "n": len(records),
        "would_stop": stops,
        "stop_fraction": round(stops / len(records), 4),
        "margin_m": {
            "median": round(statistics.median(margins), 2),
            "p10": round(percentile(margins, 0.10), 2),
            "min": round(margins[0], 2),
            "max": round(margins[-1], 2),
        },
    }


def evaluate_tracks(root: Path) -> dict:
    training = root / "training"
    tracks: dict[tuple[str, int], list[tuple[int, float, float]]] = defaultdict(list)
    poses_by_seq: dict[str, list[tuple[float, float]]] = {}

    label_paths = sorted((training / "label_02").glob("*.txt"))
    if not label_paths:
        raise FileNotFoundError(f"No KITTI tracking labels found under {training / 'label_02'}")
    for label_path in label_paths:
        seq = label_path.stem
        oxts_path = training / "oxts" / f"{seq}.txt"
        if not oxts_path.exists():
            raise FileNotFoundError(f"Missing per-frame OXTS ego poses: {oxts_path}")
        poses_by_seq[seq] = load_ego_xy(oxts_path)
        if not poses_by_seq[seq]:
            raise ValueError(f"No per-frame OXTS ego poses in {oxts_path}")
        frames = load_sequence_labels(label_path)
        if frames and max(frames) >= len(poses_by_seq[seq]):
            raise ValueError(f"OXTS poses in {oxts_path} do not cover label frame {max(frames)}")
        for frame_id, objects in sorted(frames.items()):
            for obj in objects:
                tracks[(seq, obj["track"])].append(
                    (frame_id, obj["longitudinal"], obj["lateral"])
                )

    if not tracks:
        raise ValueError("No 3D pedestrian locations loaded from KITTI tracking label_02; cannot replay policy")

    crossings: list[dict] = []
    for (seq, track_id), pts in sorted(tracks.items()):
        pts.sort(key=lambda p: p[0])
        for frame_id, lon, lat in pts:
            if lon > 0.0 and abs(lat) <= CORRIDOR_HALF_WIDTH:
                v = ego_speed_from_poses(poses_by_seq[seq], frame_id)
                free_d = lon - CAMERA_TO_BUMPER
                req = required_distance(v)
                margin = free_d - req
                crossings.append({
                    "sequence": seq,
                    "track": track_id,
                    "t0": frame_id,
                    "longitudinal_m": round(lon, 3),
                    "lateral_m": round(lat, 3),
                    "ego_speed_mps": round(v, 3),
                    "free_distance_m": round(free_d, 3),
                    "required_m": round(req, 3),
                    "margin": margin,
                    "margin_m": round(margin, 3),
                    "would_stop": free_d >= req,
                })
                break

    return {
        "parameters": {
            "corridor_half_width_m": CORRIDOR_HALF_WIDTH,
            "camera_to_bumper_m": CAMERA_TO_BUMPER,
            "reaction_s": REACTION_TIME,
            "design_decel_mps2": DESIGN_DECEL,
            "standoff_m": STANDOFF,
            "frame_dt_s": FRAME_DT,
            "pedestrian_position_frame": "KITTI rectified camera-local (lateral=x, longitudinal=z)",
            "ego_speed_source": "planar OXTS pose displacement / frame_dt_s",
        },
        "pedestrian_tracks": len(tracks),
        "corridor_crossings": len(crossings),
        "overall": summarize(crossings),
        "by_ego_speed_mps": {
            f"{lo}-{hi if hi is not None else '+'}": summarize([
                c for c in crossings if lo <= c["ego_speed_mps"] and (hi is None or c["ego_speed_mps"] < hi)
            ]) for lo, hi in SPEED_BANDS
        },
        "by_pedestrian_distance_m": {
            f"{lo}-{hi if hi is not None else '+'}": summarize([
                c for c in crossings if lo <= c["longitudinal_m"] and (hi is None or c["longitudinal_m"] < hi)
            ]) for lo, hi in DISTANCE_BANDS
        },
        "tracks": [{k: v for k, v in c.items() if k != "margin"} for c in crossings],
    }


def print_table(result: dict) -> None:
    overall = result["overall"]
    fraction = f"{overall['stop_fraction']:.1%}" if overall["n"] else "-"
    print(f"Pedestrian tracks: {result['pedestrian_tracks']} | Used: {overall['n']} | Would stop: {fraction}")
    header = f"{'Split':<26} {'N':>4} {'Stop':>6} {'Frac':>7} {'Med(m)':>8} {'P10(m)':>8} {'Min(m)':>8}"
    print(header)
    print("-" * len(header))

    def row(label: str, s: dict) -> None:
        if not s["n"]:
            print(f"{label:<26} {0:>4} {'-':>6} {'-':>7} {'-':>8} {'-':>8} {'-':>8}")
            return
        m = s["margin_m"]
        print(
            f"{label:<26} {s['n']:>4} {s['would_stop']:>6} {s['stop_fraction']:>7.3f} "
            f"{m['median']:>+8.2f} {m['p10']:>+8.2f} {m['min']:>+8.2f}"
        )

    row("Overall", result["overall"])
    for k, s in result["by_ego_speed_mps"].items():
        row(f"speed {k} m/s", s)
    for k, s in result["by_pedestrian_distance_m"].items():
        row(f"distance {k} m", s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="runs/stud-edem/kitti_tracking", help="KITTI tracking root")
    parser.add_argument("--out", default="runs/stud-edem/eval/real_tracks/policy_replay.json")
    args = parser.parse_args(argv)

    try:
        result = evaluate_tracks(Path(args.root))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print_table(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
