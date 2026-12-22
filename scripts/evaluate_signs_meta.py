#!/usr/bin/env python
"""Evaluate the sign/light detector against the collector's own annotations.

``evaluate_signs.py`` reads YOLO labels from ``labels/val``. That works for the
training dataset, but the held-out collections under ``runs/stud-edem/`` keep
sign and light boxes in ``signs/meta.jsonl`` instead: the YOLO labels there are
the road-object classes (pedestrian/cyclist/car/...), so a sign model scores
zero against them.

This script takes ground truth straight from the metadata, which is what the
collector recorded (box in image pixels + true distance). It therefore works on
any collection directory with ``images/val`` and ``signs/meta.jsonl``, and it is
the only honest way to score a sign model on data it never trained on.

Usage:
    python scripts/evaluate_signs_meta.py \
        --model runs/stud-edem/train/signs_1280/weights/best.pt \
        --raw runs/stud-edem/signs_clean_test \
        --imgsz 1280 --out runs/stud-edem/eval/meta_seed0_clean1280
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

NAMES = {0: "traffic_sign", 1: "traffic_light"}
BANDS = [(0, 15), (15, 30), (30, 50), (50, 120)]


def iou(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def band_of(distance: float) -> str:
    for low, high in BANDS:
        if low <= distance < high:
            return f"{low}-{high}m"
    return f"{BANDS[-1][0]}+m"


def read_meta(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate signs against meta.jsonl")
    parser.add_argument("--model", required=True)
    parser.add_argument("--raw", required=True, help="collection root with signs/meta.jsonl")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-images", type=int, default=0, help="0 = all frames")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images_dir = raw / "images" / "val"
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if not images:
        images_dir = raw / "images" / "train"
        images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if args.max_images:
        images = images[: args.max_images]

    meta = {row["stem"]: row for row in read_meta(raw / "signs" / "meta.jsonl")}

    model = YOLO(args.model)
    stats = {
        name: {"gt": 0, "tp": 0, "fp": 0, "bands": defaultdict(lambda: [0, 0])}
        for name in NAMES.values()
    }
    frames_with_gt = 0

    for image_path in images:
        record = meta.get(image_path.stem)
        if record is None:
            continue
        predictions = model.predict(str(image_path), imgsz=args.imgsz,
                                    conf=args.conf, device=args.device,
                                    verbose=False)[0]
        boxes = predictions.boxes
        pred_rows = [
            (int(class_id),
             (float(c[0]), float(c[1]), float(c[2]), float(c[3])))
            for coords, class_id in zip(boxes.xyxy.cpu().numpy(),
                                        boxes.cls.cpu().numpy().astype(int))
            for c in [coords]
        ]

        truth = []
        for item in record.get("signs", []):
            truth.append((0, item))
        for item in record.get("lights", []):
            truth.append((1, item))

        if truth:
            frames_with_gt += 1

        used = set()
        for class_id, item in truth:
            name = NAMES[class_id]
            box = item["box"]
            distance = item.get("distance_m")
            stats[name]["gt"] += 1
            band = band_of(distance) if distance is not None else "unknown"
            stats[name]["bands"][band][0] += 1
            best = None
            for index, (pred_class, pred_box) in enumerate(pred_rows):
                if index in used or pred_class != class_id:
                    continue
                overlap = iou(box, pred_box)
                if overlap >= 0.5 and (best is None or overlap > best[0]):
                    best = (overlap, index)
            if best is not None:
                used.add(best[1])
                stats[name]["tp"] += 1
                stats[name]["bands"][band][1] += 1

        for index, (pred_class, _) in enumerate(pred_rows):
            if index in used:
                continue
            name = NAMES.get(pred_class)
            if name is not None:
                stats[name]["fp"] += 1

    report = {"frames": len(images), "frames_with_gt": frames_with_gt}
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
