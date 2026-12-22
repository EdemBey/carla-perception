#!/usr/bin/env python
"""Measure the three monocular range estimators against telemetry.

Why this exists
---------------
`optics.tex` reports one estimator, the height prior, and measures it against
the telemetry distance. Since then the closed loop uses the ground plane and
takes the shorter of the two. This script re-derives all three variants from the
same telemetry so the appendix can compare them on equal terms, and it uses the
camera frame rather than the ego origin: the camera sits 1.5 m ahead of the ego
origin, which is worth about 1.4 m at 10 m and is part of what the old table
called "bias".

Estimators, all in metres:

    height   d = f * H_class / h_px                     (H from the class prior)
    ground   d = h_cam / tan(atan((y2 - cy) / f) + pitch)
    min      min(height, ground) when both are valid

Reference frames:

    height   compares with the 3D camera-to-object-centre distance
    ground   compares with the camera-to-object ground distance (x, y only)

Boxes whose bottom edge is clipped by the image border are excluded from the
ground row and counted separately, because their feet are outside the frame.

Usage:
    python scripts/analyse_ranging.py --dataset dataset_v8 --split val --out runs/<user>/ranging_v8_val
    python scripts/analyse_ranging.py --dataset dataset_v8 --split val --bands fine --out runs/<user>/ranging_v8_fine
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

FOCAL_PX = 640.0
IMAGE_W = 1280
IMAGE_H = 720
CAMERA_HEIGHT_M = 2.4
CAMERA_OFFSET_M = 1.5          # camera x in the ego frame
CAMERA_PITCH_DEG = 15.0
CLASS_NAMES = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}
HEIGHTS_M = {0: 1.70, 1: 1.75, 2: 1.50, 3: 3.20, 4: 1.60}
RANGES = [(0.0, 12.0, "0-12 m"), (12.0, 25.0, "12-25 m"),
          (25.0, 40.0, "25-40 m"), (40.0, 1e9, "40+ m")]
# The appendix tables use RANGES; the optics section uses FINE_RANGES (--bands fine).
FINE_RANGES = [(2.0, 8.0, "2-8 m"), (8.0, 15.0, "8-15 m"), (15.0, 25.0, "15-25 m"),
               (25.0, 40.0, "25-40 m"), (40.0, 80.0, "40-80 m"), (80.0, 1e9, "80+ m")]


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def band_of(value: float) -> str:
    for low, high, name in RANGES:
        if low <= value < high:
            return name
    return RANGES[-1][2]


def read_ego(path: Path) -> dict[str, tuple[float, float, float]]:
    out = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            out[row["frame_id"]] = (float(row["x"]), float(row["y"]),
                                    math.radians(float(row["yaw"])))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare range estimators on telemetry")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val", choices=("train", "val", "all"))
    parser.add_argument("--bands", default="coarse", choices=("coarse", "fine"),
                        help="range bands: coarse for the appendix, fine for the optics section")
    args = parser.parse_args(argv)
    global RANGES
    if args.bands == "fine":
        RANGES = FINE_RANGES

    root = Path(args.dataset)
    telemetry = root / "telemetry"
    if not telemetry.is_dir():
        raise SystemExit(f"no telemetry under {root}")

    episodes: list[int] | None = None
    if args.split != "all":
        episodes = []
        for path in (root / "images" / args.split).glob("*.jpg"):
            stem = path.stem                      # epNNN_fMMMMMM
            episodes.append(int(stem[2:].split("_", 1)[0]))

    rows: list[dict] = []
    clipped = 0
    for ego_path in sorted(telemetry.glob("ego_ep*.csv")):
        episode = int(ego_path.stem.split("ego_ep")[1])
        if episodes is not None and episode not in episodes:
            continue
        objects_path = telemetry / f"objects_ep{episode:03d}.csv"
        if not objects_path.exists():
            continue
        ego = read_ego(ego_path)
        with objects_path.open() as handle:
            for row in csv.DictReader(handle):
                pose = ego.get(row["frame_id"])
                if pose is None:
                    continue
                class_id = int(row["class_id"])
                if class_id not in HEIGHTS_M:
                    continue
                x1, y1 = float(row["bbox_x1"]), float(row["bbox_y1"])
                x2, y2 = float(row["bbox_x2"]), float(row["bbox_y2"])
                height_px = y2 - y1
                if height_px <= 2.0 or x2 <= x1:
                    continue

                dx = float(row["world_x"]) - pose[0]
                dy = float(row["world_y"]) - pose[1]
                longitudinal = dx * math.cos(pose[2]) + dy * math.sin(pose[2])
                lateral = -dx * math.sin(pose[2]) + dy * math.cos(pose[2])
                ground_range = math.hypot(longitudinal - CAMERA_OFFSET_M, lateral)
                dz = CAMERA_HEIGHT_M - float(row["world_z"])
                camera_range = math.sqrt(
                    (longitudinal - CAMERA_OFFSET_M) ** 2 + lateral ** 2 + dz ** 2)
                if camera_range < 1.0:
                    continue

                height_est = FOCAL_PX * HEIGHTS_M[class_id] / height_px
                clipped_box = y2 >= IMAGE_H - 1
                if clipped_box:
                    clipped += 1
                depression = (math.atan((y2 - IMAGE_H / 2.0) / FOCAL_PX)
                              + math.radians(CAMERA_PITCH_DEG))
                ground_est = (CAMERA_HEIGHT_M / math.tan(depression)
                              if not clipped_box and depression > math.radians(1.0)
                              else None)
                candidates = [value for value in (height_est, ground_est)
                              if value is not None and value > 0.0]

                rows.append({
                    "class": class_id,
                    "camera_range": camera_range,
                    "ground_range": ground_range,
                    "height_ratio": height_est / camera_range,
                    "height_ratio_ego": height_est / max(float(row["distance_m"]), 1e-6),
                    "ground_ratio": (ground_est / ground_range
                                     if ground_est is not None else None),
                    "min_ratio": (min(candidates) / camera_range
                                  if candidates else None),
                    "height_error": height_est - camera_range,
                    "ground_error": (ground_est - ground_range
                                     if ground_est is not None else None),
                    "min_error": (min(candidates) - camera_range
                                  if candidates else None),
                })

    def summarise(selected: list[dict]) -> dict:
        height = [row["height_ratio"] for row in selected]
        height_ego = [row["height_ratio_ego"] for row in selected]
        ground = [row["ground_ratio"] for row in selected if row["ground_ratio"]]
        both = [row["min_ratio"] for row in selected if row["min_ratio"]]
        return {
            "boxes": len(selected),
            "height_median": median(height),
            "height_median_ego_frame": median(height_ego),
            "height_p10": round(quantile(height, 0.1), 3) if height else None,
            "height_p90": round(quantile(height, 0.9), 3) if height else None,
            "ground_median": median(ground),
            "ground_valid_share": round(len(ground) / len(selected), 3) if selected else None,
            "min_median": median(both),
            "overestimate_share": (round(sum(1 for value in both if value > 1.0) / len(both), 3)
                                   if both else None),
            "height_error_median": median([row["height_error"] for row in selected]),
            "min_error_median": median([row["min_error"] for row in selected
                                        if row["min_error"] is not None]),
        }

    summary: dict = {
        "dataset": str(root),
        "split": args.split,
        "boxes": len(rows),
        "clipped_boxes": clipped,
        "per_class": {},
        "pedestrian_by_range": {},
        "all_by_range": {},
    }
    for class_id in sorted({row["class"] for row in rows}):
        selected = [row for row in rows if row["class"] == class_id]
        summary["per_class"][CLASS_NAMES[class_id]] = summarise(selected)

    for low, high, name in RANGES:
        pedestrians = [row for row in rows
                       if row["class"] == 0 and low <= row["ground_range"] < high]
        summary["pedestrian_by_range"][name] = summarise(pedestrians)
        all_classes = [row for row in rows if low <= row["ground_range"] < high]
        summary["all_by_range"][name] = summarise(all_classes)
        summary.setdefault("by_class_range", {})
        for cid, cname in CLASS_NAMES.items():
            sel = [row for row in rows if row["class"] == cid and low <= row["ground_range"] < high]
            if sel:
                summary["by_class_range"].setdefault(cname, {})[name] = summarise(sel)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ranging.json").write_text(json.dumps(summary, indent=2))

    lines = ["# Range estimator comparison", "",
             f"dataset `{root}`, split `{args.split}`, {len(rows)} boxes "
             f"({clipped} with the bottom edge clipped)", "",
             "| class | boxes | height median | p10-p90 | ground median | ground valid | "
             "min median | overestimated |", "|---|---|---|---|---|---|---|---|"]
    for name, block in summary["per_class"].items():
        lines.append(
            f"| {name} | {block['boxes']} | {block['height_median']} | "
            f"{block['height_p10']}--{block['height_p90']} | {block['ground_median']} | "
            f"{block['ground_valid_share']} | {block['min_median']} | "
            f"{block['overestimate_share']} |")
    lines += ["", "## Pedestrians by range", "",
              "| range | boxes | height median | ground median | ground valid | "
              "min median | overestimated |", "|---|---|---|---|---|---|---|"]
    for name, block in summary["pedestrian_by_range"].items():
        lines.append(
            f"| {name} | {block['boxes']} | {block['height_median']} | "
            f"{block['ground_median']} | {block['ground_valid_share']} | "
            f"{block['min_median']} | {block['overestimate_share']} |")
    lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
