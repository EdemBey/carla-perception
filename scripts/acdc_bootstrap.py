#!/usr/bin/env python
"""acdc_bootstrap.py - paired bootstrap for the ACDC fog AP difference.

The fog val split holds 62 pedestrians over 100 images, so an AP gap of 0.02
may be one box. This resamples images with replacement, recomputes AP50 for
each model on the same resample, and reports the distribution of the paired
difference.

Usage:
    python scripts/acdc_bootstrap.py --root data/datasets/acdc \
        --model v7=runs/stud-edem/train/pool_v7_yolo26s_s0/weights/best.pt \
        --model v8=runs/stud-edem/train/pool_v8_yolo26s_s0/weights/best.pt \
        --condition fog --iters 1000 --out runs/stud-edem/eval/acdc/fog_bootstrap.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from evaluate_acdc import load_condition  # noqa: E402
from evaluate_kitti import average_precision, greedy_match  # noqa: E402


def per_image(detector, root: Path, frames: list[dict]) -> list[dict]:
    rows = []
    for frame in frames:
        image = cv2.imread(str(root / "rgb_anon" / frame["file_name"]))
        if image is None:
            continue
        boxes = [b for b in detector.detect(image) if b.class_id == 0]
        dets = [([b.x1, b.y1, b.x2, b.y2], b.confidence) for b in boxes]
        is_tp, _ = greedy_match(dets, frame["pedestrians"], 0.5)
        rows.append({"records": [(conf, flag) for (_, conf), flag in zip(dets, is_tp)],
                     "npos": len(frame["pedestrians"])})
    return rows


def ap_of(rows: list[dict], indices: list[int]) -> float | None:
    records = [r for i in indices for r in rows[i]["records"]]
    npos = sum(rows[i]["npos"] for i in indices)
    return average_precision(records, npos)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/datasets/acdc")
    parser.add_argument("--model", action="append", required=True, help="name=path")
    parser.add_argument("--condition", default="fog")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default="0")
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from perception.detector import Detector

    root = Path(args.root)
    frames = load_condition(root, args.condition, "val")
    models = [item.split("=", 1) for item in args.model]

    rows = {}
    for name, weights in models:
        detector = Detector(weights, device=args.device, confidence=0.05,
                            image_size=args.imgsz)
        rows[name] = per_image(detector, root, frames)
        print(name, "images", len(rows[name]), "boxes",
              sum(r["npos"] for r in rows[name]), flush=True)

    count = len(rows[models[0][0]])
    rng = random.Random(0)
    draws = {name: [] for name, _ in models}
    pairs = []
    for _ in range(args.iters):
        indices = [rng.randrange(count) for _ in range(count)]
        values = {name: ap_of(rows[name], indices) for name, _ in models}
        for name, value in values.items():
            if value is not None:
                draws[name].append(value)
        first, second = models[0][0], models[1][0]
        if values[first] is not None and values[second] is not None:
            pairs.append(values[second] - values[first])

    def summary(values):
        values = sorted(values)
        return {"mean": round(float(np.mean(values)), 4),
                "lo": round(values[int(0.025 * len(values))], 4),
                "hi": round(values[int(0.975 * len(values))], 4)}

    result = {
        "condition": args.condition,
        "iters": args.iters,
        "images": count,
        "pedestrians": sum(r["npos"] for r in rows[models[0][0]]),
        "models": {name: summary(draws[name]) for name, _ in models},
        "paired_difference": summary(pairs),
        "difference_excludes_zero": not (pairs and min(pairs) <= 0 <= max(pairs)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
