#!/usr/bin/env python
"""fog_sweep_eval.py - recall against range for several fog distances.

The sweep dataset (jobs/fog_sweep.sh) holds the same town under the same fog
density at four saturation distances: 12, 20, 30 and 60 m. This script runs one
detector over it and writes recall per ten-metre range bin for each level, so
that the claim "detection dies at the visibility limit" can be drawn as four
curves that collapse at their own limit instead of being stated for one preset.

Usage:
    .venv/bin/python scripts/fog_sweep_eval.py \
        --dataset runs/<user>/fog_sweep \
        --model runs/<user>/train/v6_yolo26s/weights/best.pt \
        --out runs/<user>/fog_sweep/eval --device cuda:1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PEDESTRIAN = 0
BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 90)]
# Two ladders are supported: fog distance (the first sweep) and fog density at a
# fixed 40 m distance (the one the report uses, because distance alone barely
# changes the picture near the car).
LEVELS = {
    "DenseFog": ("distance_m", 12.0),
    "Fog20": ("distance_m", 20.0),
    "Fog30": ("distance_m", 30.0),
    "Fog60": ("distance_m", 60.0),
    "FogD0": ("density", 0.0),
    "FogD30": ("density", 30.0),
    "FogD60": ("density", 60.0),
    "FogD90": ("density", 90.0),
}


def weather_by_episode(dataset: Path) -> dict[int, str]:
    out = {}
    for path in sorted((dataset / "telemetry").glob("ego_*.csv")):
        with path.open() as handle:
            row = next(csv.DictReader(handle), None)
        if not row:
            continue
        episode = int(row["episode"])
        out[episode] = row["weather"]
    return out


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, cx, cy, w, h = parts[:5]
        cx, cy, w, h = map(float, (cx, cy, w, h))
        rows.append((int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return rows


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def range_at(depth: np.ndarray, box, width: int, height: int) -> float | None:
    row = int(round((box[3] - 0.01) * (height - 1)))
    row = max(0, min(height - 1, row))
    centre = int(round((box[0] + box[2]) / 2 * (width - 1)))
    half = max(1, int((box[2] - box[0]) * width * 0.15))
    cols = [c for c in range(centre - half, centre + half + 1) if 0 <= c < width]
    if not cols:
        return None
    values = depth[row, cols].astype(np.float32)
    values = values[np.isfinite(values) & (values > 0.1) & (values < 900.0)]
    return float(np.median(values)) if values.size else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--tau", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO

    dataset = Path(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    weather_of = weather_by_episode(dataset)
    model = YOLO(args.model)

    totals = defaultdict(int)
    found = defaultdict(int)
    per_level_total = defaultdict(int)
    per_level_found = defaultdict(int)

    for image_path in sorted((dataset / "images" / "train").glob("*.jpg")):
        stem = image_path.stem
        try:
            episode = int(stem.split("_")[0][2:])
        except ValueError:
            continue
        weather = weather_of.get(episode)
        if weather not in LEVELS:
            continue
        label = dataset / "labels" / "train" / f"{stem}.txt"
        depth_path = dataset / "depth" / "train" / f"{stem}.npy"
        depth = np.load(depth_path) if depth_path.exists() else None
        result = model.predict(str(image_path), imgsz=args.imgsz, conf=0.01,
                               iou=0.7, max_det=100, device=args.device,
                               verbose=False)[0]
        height, width = result.orig_shape

        gts = [gt for gt in read_label(label) if gt[0] == PEDESTRIAN]
        preds = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(),
                                       boxes.conf.cpu().numpy(),
                                       boxes.cls.cpu().numpy().astype(int)):
                if int(cls) == PEDESTRIAN and conf >= args.tau:
                    preds.append((conf, [float(v) / width if i % 2 == 0 else float(v) / height
                                         for i, v in enumerate(xyxy)]))

        used = [False] * len(gts)
        for conf, box in sorted(preds, key=lambda p: -p[0]):
            best, best_iou = -1, 0.5
            for index, gt in enumerate(gts):
                if used[index]:
                    continue
                score = iou(box, gt[1:5])
                if score >= best_iou:
                    best, best_iou = index, score
            if best >= 0:
                used[best] = True

        for index, gt in enumerate(gts):
            rng = range_at(depth, gt[1:5], width, height) if depth is not None else None
            if rng is None:
                continue
            for low, high in BINS:
                if low <= rng < high:
                    totals[(weather, low, high)] += 1
                    per_level_total[weather] += 1
                    if used[index]:
                        found[(weather, low, high)] += 1
                        per_level_found[weather] += 1
                    break

    result = {"tau": args.tau, "levels": {}, "bins": BINS}
    for weather, (quantity, value) in LEVELS.items():
        bins = []
        for low, high in BINS:
            n = totals[(weather, low, high)]
            bins.append({"low": low, "high": high, "centre": (low + high) / 2,
                         "n": n, "recall": (found[(weather, low, high)] / n) if n >= 10 else None})
        result["levels"][weather] = {
            "quantity": quantity,
            "value": value,
            "objects": per_level_total[weather],
            "recall": (per_level_found[weather] / per_level_total[weather]
                       if per_level_total[weather] else None),
            "bins": bins,
        }

    (out / "fog_sweep.json").write_text(json.dumps(result, indent=2))
    for weather, level in result["levels"].items():
        print(f"{weather:9} {level['quantity']} {level['value']:>5.0f}  "
              f"objects {level['objects']:5d}  recall {level['recall']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
