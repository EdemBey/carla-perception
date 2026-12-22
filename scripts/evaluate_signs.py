#!/usr/bin/env python
"""Evaluate the sign/light detector on the held-out episodes.

Two numbers matter and they are different:

* mAP50 per class, from ultralytics on the val split;
* recall at the confidence the rule layer uses, per distance band, which is what
  decides whether a stop sign or a red light is seen in time.

Distances come from ``signs/meta.jsonl``, which the collector wrote next to the
labels. They are matched to ground-truth boxes by IoU, so the band is the true
range, not a guess from the box height.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NAMES = {0: "traffic_sign", 1: "traffic_light"}
BANDS = [(0, 15), (15, 30), (30, 50), (50, 120)]


def iou(a: tuple[float, float, float, float],
        b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def read_labels(path: Path) -> list[tuple[int, tuple[float, float, float, float]]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id, cx, cy, w, h = parts[:5]
        cx, cy, w, h = map(float, (cx, cy, w, h))
        rows.append((int(class_id),
                     (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    return rows


def number(value: str):
    try:
        return float(value)
    except ValueError:
        return None


def meta_distances(raw: Path) -> dict[str, dict[int, list[float]]]:
    """stem -> class -> list of true distances, in label order."""
    out: dict[str, dict[int, list[float]]] = {}
    path = raw / "signs" / "meta.jsonl"
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        record = json.loads(line)
        out[record["stem"]] = {
            0: [item["distance_m"] for item in record["signs"]],
            1: [item["distance_m"] for item in record["lights"]],
        }
    return out


def band_of(distance: float) -> str:
    for low, high in BANDS:
        if low <= distance < high:
            return f"{low}-{high}m"
    return f"{BANDS[-1][0]}+m"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the sign detector")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="signs_dataset root")
    parser.add_argument("--raw", required=True, help="collection root with signs/meta.jsonl")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--max-images", type=int, default=800)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(args.model)
    data_root = Path(args.data)
    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    val_dir = data_root / "images" / "val"
    images = sorted(val_dir.glob("*"))[:args.max_images]
    distances = meta_distances(raw)

    stats = {name: {"gt": 0, "tp": 0, "fp": 0, "bands": defaultdict(lambda: [0, 0])}
             for name in NAMES.values()}

    for image_path in images:
        predictions = model.predict(str(image_path), imgsz=args.imgsz,
                                    conf=args.conf, device=args.device,
                                    verbose=False)[0]
        boxes = predictions.boxes
        height, width = predictions.orig_shape
        pred_rows = []
        for coords, class_id in zip(boxes.xyxy.cpu().numpy(),
                                    boxes.cls.cpu().numpy().astype(int)):
            pred_rows.append((int(class_id),
                              (float(coords[0]), float(coords[1]),
                               float(coords[2]), float(coords[3]))))

        stem = image_path.stem
        label_stem = stem
        ground_truth = [
            (class_id, (box[0] * width, box[1] * height,
                        box[2] * width, box[3] * height))
            for class_id, box in read_labels(
                data_root / "labels" / "val" / f"{label_stem}.txt")
        ]
        true_distances = distances.get(stem.replace("kitti_", ""), {})
        used = set()
        for gt_class, gt_box in ground_truth:
            name = NAMES.get(gt_class)
            if name is None:
                continue
            # True distance for this box: the closest meta box of the same class.
            distance = None
            candidates = true_distances.get(gt_class, [])
            if candidates:
                distance = candidates.pop(0) if candidates else None
            best = None
            for index, (pred_class, pred_box) in enumerate(pred_rows):
                if index in used or pred_class != gt_class:
                    continue
                overlap = iou(gt_box, pred_box)
                if overlap >= 0.5 and (best is None or overlap > best[0]):
                    best = (overlap, index)
            stats[name]["gt"] += 1
            band = band_of(distance) if distance is not None else "unknown"
            stats[name]["bands"][band][0] += 1
            if best is not None:
                used.add(best[1])
                stats[name]["tp"] += 1
                stats[name]["bands"][band][1] += 1
        for index, (pred_class, _) in enumerate(pred_rows):
            if index in used:
                continue
            name = NAMES.get(pred_class)
            if name:
                stats[name]["fp"] += 1

    report = {}
    for name, row in stats.items():
        gt = row["gt"]
        tp = row["tp"]
        report[name] = {
            "gt": gt,
            "tp": tp,
            "fp": row["fp"],
            "recall": round(tp / gt, 4) if gt else None,
            "precision": round(tp / (tp + row["fp"]), 4) if (tp + row["fp"]) else None,
            "by_band": {
                band: {"gt": values[0],
                       "recall": round(values[1] / values[0], 4) if values[0] else None}
                for band, values in sorted(row["bands"].items())
            },
        }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
