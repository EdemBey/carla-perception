#!/usr/bin/env python
"""check_inpath_pedestrians.py - audit standing pedestrians inside the ego lane.

Why this exists
---------------
`spawn_pedestrians_sidewalk` places walkers by offsetting a point on the ego's
forward ray. On curved roads and at junctions that ray leaves the lane, so a
walker could land in the driving lane and block the autopilot. dataset_v6
contains that defect: 24.5% of stopped frames on Town10HD and 17.3% on Town03
had a motionless pedestrian within 12 m ahead and under 1.75 m from the ego
axis, against 0.7% on Town01.

Stage 1 added a lane-type check (`WorldManager._is_offroad`). This script is how
the fix is judged: run it on the old dataset and on a pilot collected with the
fixed spawner, and compare.

Definition used here
--------------------
A pedestrian counts when, during a frame in which the ego is stopped
(speed < 0.5 m/s):
  * its world position is stable within 0.10 m between consecutive saved
    frames of the same episode (it is standing, not walking), and
  * it is 0 < longitudinal < 12 m ahead of the ego, and
  * |lateral| < 1.75 m from the ego axis.

Standing pedestrians on the sidewalk are expected and are not counted, because
their lateral offset is larger.

Usage:
    .venv/bin/python scripts/check_inpath_pedestrians.py \
        --dataset /srv/carla/carla-project/dataset_v6 \
        --dataset /srv/carla/carla-project/dataset_v7_pilot
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STOPPED_SPEED_MPS = 0.5
AHEAD_LIMIT_M = 12.0
LANE_HALF_WIDTH_M = 1.75
STATIC_MOVE_M = 0.10
PEDESTRIAN_CLASS = "0"


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def standing_actors(objects: dict[int, list[dict]]) -> set[str]:
    positions: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for frame_id, rows in objects.items():
        for row in rows:
            if row["class_id"] != PEDESTRIAN_CLASS:
                continue
            positions[row["actor_id"]][frame_id] = (
                float(row["world_x"]),
                float(row["world_y"]),
            )

    standing: set[str] = set()
    for actor_id, seen in positions.items():
        frames = sorted(seen)
        if len(frames) < 2:
            continue
        worst = max(
            math.dist(seen[previous], seen[current])
            for previous, current in zip(frames, frames[1:])
        )
        if worst < STATIC_MOVE_M:
            standing.add(actor_id)
    return standing


def analyse_episode(ego_path: Path, objects_path: Path) -> dict:
    ego = {int(row["frame_id"]): row for row in read_rows(ego_path)}
    objects: dict[int, list[dict]] = defaultdict(list)
    if objects_path.exists():
        for row in read_rows(objects_path):
            objects[int(row["frame_id"])].append(row)

    standing = standing_actors(objects)
    map_name = next(iter(ego.values()))["map"] if ego else "unknown"

    stopped = 0
    in_path = 0
    laterals: list[float] = []

    for frame_id, row in ego.items():
        if float(row["speed_mps"]) >= STOPPED_SPEED_MPS:
            continue
        stopped += 1

        yaw = math.radians(float(row["yaw"]))
        forward = (math.cos(yaw), math.sin(yaw))
        right = (-math.sin(yaw), math.cos(yaw))
        ego_x = float(row["x"])
        ego_y = float(row["y"])

        hit = False
        for obj in objects.get(frame_id, []):
            if obj["class_id"] != PEDESTRIAN_CLASS:
                continue
            if obj["actor_id"] not in standing:
                continue
            dx = float(obj["world_x"]) - ego_x
            dy = float(obj["world_y"]) - ego_y
            longitudinal = dx * forward[0] + dy * forward[1]
            lateral = dx * right[0] + dy * right[1]
            if 0.0 < longitudinal < AHEAD_LIMIT_M:
                laterals.append(abs(lateral))
                if abs(lateral) < LANE_HALF_WIDTH_M:
                    hit = True
        if hit:
            in_path += 1

    return {
        "map": map_name,
        "stopped_frames": stopped,
        "in_path_frames": in_path,
        "laterals": laterals,
    }


def analyse_dataset(dataset: Path) -> dict:
    telemetry = dataset / "telemetry"
    if not telemetry.is_dir():
        raise SystemExit(f"no telemetry under {dataset}")

    by_map: dict[str, dict] = defaultdict(
        lambda: {"stopped_frames": 0, "in_path_frames": 0, "laterals": []})

    for ego_path in sorted(telemetry.glob("ego_ep*.csv")):
        episode = ego_path.stem.split("ep")[-1]
        objects_path = telemetry / f"objects_ep{episode}.csv"
        result = analyse_episode(ego_path, objects_path)
        entry = by_map[result["map"]]
        entry["stopped_frames"] += result["stopped_frames"]
        entry["in_path_frames"] += result["in_path_frames"]
        entry["laterals"].extend(result["laterals"])
    return by_map


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def report(name: str, by_map: dict[str, dict]) -> None:
    print(f"\n== {name} ==")
    print(f"{'map':<10}{'stopped':>9}{'in path':>9}{'share':>9}"
          f"{'lat p10':>9}{'lat med':>9}")
    total_stopped = total_in_path = 0
    for map_name in sorted(by_map):
        entry = by_map[map_name]
        stopped = entry["stopped_frames"]
        in_path = entry["in_path_frames"]
        total_stopped += stopped
        total_in_path += in_path
        share = 100.0 * in_path / stopped if stopped else 0.0
        laterals = entry["laterals"]
        print(f"{map_name:<10}{stopped:>9}{in_path:>9}{share:>8.1f}%"
              f"{percentile(laterals, 0.10):>9.1f}{percentile(laterals, 0.50):>9.1f}")
    share = 100.0 * total_in_path / total_stopped if total_stopped else 0.0
    print(f"{'ALL':<10}{total_stopped:>9}{total_in_path:>9}{share:>8.1f}%")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit standing pedestrians inside the ego lane")
    parser.add_argument("--dataset", action="append", required=True,
                        help="repeatable; each dataset is reported separately")
    args = parser.parse_args(argv)

    for raw in args.dataset:
        dataset = Path(raw).resolve()
        report(str(dataset), analyse_dataset(dataset))
    return 0


if __name__ == "__main__":
    sys.exit(main())
