#!/usr/bin/env python
"""check_sync.py - offline audit of image/pose alignment in a saved dataset.

Why this exists
---------------
Saved depth is what the simulator rendered. Telemetry is the live ego pose
used to project the 3D boxes into that image. If the two are offset by L
seconds, then at render time the camera was L*v metres behind the pose, so the
depth measured to a *stationary* object is overestimated by about L*v.

Fitting L over many stationary objects recovers the offset without a
simulator, a GPU, or any access to CARLA. A dataset that is in sync fits
L = 0. A dataset that hands out one sensor frame too old fits L = sensor_tick.

Method
------
For every usable observation we compare two numbers for the same object:

    d_depth = median depth in the central 30% of the projected box
    d_geom(L) = | actor_world - (camera_world - L * speed * forward) |

The residual is d_depth - d_geom(L). Because d_depth and d_geom are measured
from different origins (the depth camera looks at the nearest surface, the
telemetry records the actor origin), each class has a constant offset. We
subtract the per-class median, then take the standard deviation over all
samples. The L that minimises that spread is the fitted lag.

The homogeneity filter (std < 1.0 m in the sampled window) is essential: a box
centre often lands on background, and without the filter the residual spread is
about 14.6 m instead of 0.84 m, which makes the fit meaningless.

Exit code
---------
0  best lag <= 0.10 s and at least 50 usable samples
1  otherwise (the dataset cannot be shown to be in sync)

Read-only. This script never writes inside the dataset. It does not import
carla.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
EDGE_MARGIN_PX = 10
MIN_BBOX_AREA = 5000.0
MIN_WINDOW_STD_M = 1.0
MIN_DEPTH_M = 4.0
MAX_DEPTH_M = 70.0
STATIC_MOVE_M = 0.05
SPLIT_SEED = 42
TRAIN_VAL_SPLIT = 0.8
LAGS = [round(0.05 * i, 2) for i in range(13)]   # 0.00 .. 0.60
MAX_ACCEPTABLE_LAG_S = 0.10
MIN_SAMPLES = 50


def split_for(episode: int) -> str:
    """Mirror DatasetWriter.split_for: deterministic split per episode."""
    rng = random.Random(f"{SPLIT_SEED}:{episode}")
    return "train" if rng.random() < TRAIN_VAL_SPLIT else "val"


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def depth_path(dataset: Path, episode: int, frame_id: int) -> Path:
    # :03d keeps short episode numbers padded and leaves five-digit ones alone,
    # which is what dataset_writer.write_frame produces.
    stem = f"ep{episode:03d}_f{frame_id:06d}"
    return dataset / "depth" / split_for(episode) / f"{stem}.npy"


def static_actors(objects: dict[int, list[dict]]) -> set[str]:
    """Actor ids whose world position barely moves between saved frames."""
    positions: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for frame_id, rows in objects.items():
        for row in rows:
            positions[row["actor_id"]][frame_id] = (
                float(row["world_x"]),
                float(row["world_y"]),
            )

    static: set[str] = set()
    for actor_id, seen in positions.items():
        frames = sorted(seen)
        if len(frames) < 2:
            continue
        worst = 0.0
        for previous, current in zip(frames, frames[1:]):
            worst = max(worst, math.dist(seen[previous], seen[current]))
        if worst < STATIC_MOVE_M:
            static.add(actor_id)
    return static


def collect_candidates(dataset: Path, max_episodes: int | None) -> list[dict]:
    telemetry = dataset / "telemetry"
    ego_files = sorted(telemetry.glob("ego_ep*.csv"))
    if not ego_files:
        raise SystemExit(f"no telemetry in {telemetry}")
    if max_episodes is not None:
        ego_files = ego_files[:max_episodes]

    candidates: list[dict] = []
    for index, ego_path in enumerate(ego_files, start=1):
        episode = int(ego_path.stem.split("ep")[-1])
        objects_path = telemetry / f"objects_ep{episode:03d}.csv"
        if not objects_path.exists():
            continue

        ego = {int(row["frame_id"]): row for row in read_rows(ego_path)}
        objects: dict[int, list[dict]] = defaultdict(list)
        for row in read_rows(objects_path):
            objects[int(row["frame_id"])].append(row)
        static = static_actors(objects)

        for frame_id, ego_row in ego.items():
            usable = [
                row for row in objects.get(frame_id, [])
                if row["class_id"] in ("2", "3")
                and row["actor_id"] in static
                and float(row["bbox_area"]) > MIN_BBOX_AREA
                and float(row["bbox_x1"]) > EDGE_MARGIN_PX
                and float(row["bbox_x2"]) < IMAGE_WIDTH - EDGE_MARGIN_PX
                and float(row["bbox_y1"]) > EDGE_MARGIN_PX
                and float(row["bbox_y2"]) < IMAGE_HEIGHT - EDGE_MARGIN_PX
            ]
            if usable:
                candidates.append({
                    "episode": episode,
                    "frame_id": frame_id,
                    "ego": ego_row,
                    "objects": usable,
                })

        if index % 50 == 0:
            print(f"  scanned {index}/{len(ego_files)} episodes, "
                  f"{len(candidates)} candidate frames", file=sys.stderr)

    return candidates


def camera_world(ego_row: dict) -> tuple[float, float, float]:
    yaw = math.radians(float(ego_row["yaw"]))
    return (
        float(ego_row["x"]) + 1.5 * math.cos(yaw),
        float(ego_row["y"]) + 1.5 * math.sin(yaw),
        float(ego_row["z"]) + 2.4,
    )


def forward_vector(ego_row: dict) -> tuple[float, float, float]:
    yaw = math.radians(float(ego_row["yaw"]))
    return (math.cos(yaw), math.sin(yaw), 0.0)


def measure(dataset: Path, candidates: list[dict], max_frames: int) -> list[dict]:
    """Turns candidate frames into depth/geometry samples."""
    # Stratify by speed so both stopped and moving frames are represented:
    # the lag term only shows up where the ego moves.
    candidates = sorted(candidates, key=lambda item: float(item["ego"]["speed_mps"]))
    half = max_frames // 2
    chosen = candidates[:half] + candidates[-half:] if len(candidates) > max_frames else candidates

    samples: list[dict] = []
    missing_depth = 0
    for item in chosen:
        path = depth_path(dataset, item["episode"], item["frame_id"])
        if not path.exists():
            missing_depth += 1
            continue
        depth = np.load(path).astype(np.float32)
        camera = camera_world(item["ego"])
        forward = forward_vector(item["ego"])
        speed = float(item["ego"]["speed_mps"])

        for row in item["objects"]:
            x1, y1, x2, y2 = (float(row[key]) for key in
                              ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
            qx1 = int(x1 + (x2 - x1) * 0.35)
            qx2 = int(x1 + (x2 - x1) * 0.65)
            qy1 = int(y1 + (y2 - y1) * 0.35)
            qy2 = int(y1 + (y2 - y1) * 0.65)
            window = depth[qy1:qy2, qx1:qx2]
            if window.size < 60:
                continue
            if float(np.std(window)) > MIN_WINDOW_STD_M:
                continue
            measured = float(np.median(window))
            if not (MIN_DEPTH_M < measured < MAX_DEPTH_M):
                continue
            samples.append({
                "speed": speed,
                "camera": camera,
                "forward": forward,
                "depth": measured,
                "actor": (float(row["world_x"]), float(row["world_y"]),
                          float(row["world_z"])),
                "class_id": row["class_id"],
            })

    if missing_depth:
        print(f"  {missing_depth} candidate frames had no depth file", file=sys.stderr)
    return samples


def spread_at(samples: list[dict], lag: float) -> tuple[float, dict[str, float]]:
    """Residual spread after removing the per-class constant offset."""
    by_class: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        camera = tuple(
            sample["camera"][axis] - lag * sample["speed"] * sample["forward"][axis]
            for axis in range(3)
        )
        residual = sample["depth"] - math.dist(camera, sample["actor"])
        by_class[sample["class_id"]].append(residual)

    parts = []
    offsets = {}
    for class_id, values in by_class.items():
        array = np.asarray(values, dtype=np.float64)
        median = float(np.median(array))
        offsets[class_id] = median
        parts.append(array - median)
    return float(np.std(np.concatenate(parts))), offsets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit image/pose alignment from a saved dataset (no simulator)")
    parser.add_argument("--dataset", required=True, help="Path to a dataset directory")
    parser.add_argument("--max-frames", type=int, default=400,
                        help="Maximum candidate frames to sample")
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="Only scan the first N telemetry episodes (speed)")
    args = parser.parse_args(argv)

    dataset = Path(args.dataset).resolve()
    if not (dataset / "telemetry").is_dir():
        raise SystemExit(f"no telemetry directory under {dataset}")

    print(f"dataset: {dataset}")
    candidates = collect_candidates(dataset, args.max_episodes)
    print(f"candidate frames: {len(candidates)}")
    if not candidates:
        print("FAIL: no candidate frames; nothing to measure")
        return 1

    samples = measure(dataset, candidates, args.max_frames)
    print(f"usable samples:   {len(samples)}")
    if len(samples) < MIN_SAMPLES:
        print(f"FAIL: fewer than {MIN_SAMPLES} usable samples; cannot fit a lag")
        return 1

    print("\n  lag L (s)   residual spread (m)")
    results = []
    for lag in LAGS:
        spread, _ = spread_at(samples, lag)
        results.append((lag, spread))
        print(f"    {lag:5.2f}       {spread:8.3f}")

    best_lag, best_spread = min(results, key=lambda item: item[1])
    print(f"\nbest lag: {best_lag:.2f} s  (residual spread {best_spread:.3f} m)")

    for label, predicate in (
        ("slow (<0.6 m/s)", lambda value: value < 0.6),
        ("fast (>6 m/s)", lambda value: value > 6.0),
    ):
        group = [sample for sample in samples if predicate(sample["speed"])]
        if not group:
            continue
        errors = [
            sample["depth"] - math.dist(sample["camera"], sample["actor"])
            for sample in group
        ]
        print(f"{label:16s} n={len(group):4d}  mean speed "
              f"{np.mean([s['speed'] for s in group]):5.2f} m/s  "
              f"error(L=0) mean {np.mean(errors):6.2f} m  "
              f"median {np.median(errors):6.2f} m")

    monotonic = all(
        results[i + 1][1] >= results[i][1]
        for i in range(len(results) - 1) if results[i][0] >= best_lag
    )
    if best_lag > MAX_ACCEPTABLE_LAG_S:
        print(f"\nFAIL: best lag {best_lag:.2f} s exceeds {MAX_ACCEPTABLE_LAG_S:.2f} s")
        return 1
    if not monotonic:
        print("\nWARN: residual spread does not rise monotonically past the best lag; "
              "the fit is noisy, interpret the number with care")
    print(f"\nPASS: image and pose are aligned within {MAX_ACCEPTABLE_LAG_S:.2f} s "
          f"(best lag {best_lag:.2f} s, {len(samples)} samples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
