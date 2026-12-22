#!/usr/bin/env python
"""evaluate_real_tracks.py - pedestrian detection range on real driving sequences.

What this answers
-----------------
The closed loop measures, in CARLA, at what distance the detector first
confirms a pedestrian. This script measures the same quantity on real camera
sequences with 3D ground truth (KITTI tracking), so the simulated range can be
set against a real one.

For every pedestrian track it finds the first frame at which the detector has
matched the person in two of the last three frames (the closed loop's rule) and
records the pedestrian's distance there. Two counters, as in the closed loop:
"object" accepts a pedestrian, cyclist or motorcycle box (what a class-agnostic
brake can act on), "class" requires the pedestrian label. Matching is IoU >= 0.3
against the tight KITTI box, because CARLA labels are projected 3D boxes and
larger by convention (see evaluate_kitti.py).

Only tracks that are first seen at least --min-start metres away and come
closer are scored for range, so each one gives the detector room to find it.
Per-frame recall by distance is reported for all pedestrian boxes as well.

KITTI tracking and KITTI object come from the same raw drives: a model trained
on KITTI object images (kitti_mix) is not cleanly held out here.

Usage:
    python scripts/evaluate_real_tracks.py --root runs/<user>/kitti_tracking \
        --model runs/<user>/train/pool_v8_yolo26s_s0/weights/best.pt \
        --imgsz 1280 --out runs/<user>/eval/real_tracks/pool_v8_1280.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PEDESTRIAN_TYPES = {"Pedestrian"}
UPRIGHT = (0, 1, 4)
BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 60)]


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_sequence_labels(path: Path) -> dict[int, list[dict]]:
    """frame -> pedestrian objects with track id, box, distance and occlusion."""
    frames: dict[int, list[dict]] = defaultdict(list)
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 17 or parts[2] not in PEDESTRIAN_TYPES:
            continue
        x, z = float(parts[13]), float(parts[15])
        frames[int(parts[0])].append({
            "track": int(parts[1]),
            "occluded": int(parts[4]),
            "box": [float(v) for v in parts[6:10]],
            "lateral": x,
            "longitudinal": z,
            "distance": (x * x + z * z) ** 0.5,
        })
    return frames


def matched(box: list[float], detections: list, classes: tuple[int, ...],
            confidence: float, threshold: float = 0.3) -> bool:
    return any(d.class_id in classes and d.confidence >= confidence
               and iou(box, [d.x1, d.y1, d.x2, d.y2]) >= threshold for d in detections)


def first_confirmed_index(flags: list[bool]) -> int | None:
    """Index of the first sample matched in two of the last three samples."""
    for index in range(2, len(flags)):
        if sum(flags[index - 2:index + 1]) >= 2:
            return index
    return None


def first_confirmed(history: list[tuple[float, bool]]) -> float | None:
    """Distance at the first frame matched in two of the last three frames."""
    index = first_confirmed_index([flag for _, flag in history])
    return None if index is None else history[index][0]


def summary(values: list[float]) -> dict:
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {"n": len(values), "median": round(statistics.median(values), 2),
            "second_lowest": round(values[1], 2) if len(values) > 1 else None,
            "max": round(values[-1], 2)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="KITTI tracking root (training/...)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--coco", action="store_true", help="model emits COCO class ids")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.25,
                        help="confidence the closed loop uses")
    parser.add_argument("--min-start", type=float, default=20.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import cv2

    from perception.detector import COCO_TO_PROJECT, Detector

    detector = Detector(args.model, device=args.device, confidence=0.05,
                        image_size=args.imgsz,
                        class_map=COCO_TO_PROJECT if args.coco else None)
    root = Path(args.root) / "training"
    tracks: dict[tuple[str, int], dict[str, list]] = defaultdict(
        lambda: {"object": [], "class": []})
    per_bin = {name: defaultdict(lambda: [0, 0]) for name in ("object", "class", "object_unoccluded")}
    started = time.time()
    frames_done = 0
    for label_path in sorted((root / "label_02").glob("*.txt")):
        sequence = label_path.stem
        labels = load_sequence_labels(label_path)
        if not labels:
            continue
        for frame_id in range(0, max(labels) + 1):
            objects = labels.get(frame_id, [])
            if not objects:
                continue
            image = cv2.imread(str(root / "image_02" / sequence / f"{frame_id:06d}.png"))
            if image is None:
                continue
            detections = detector.detect(image)
            frames_done += 1
            for obj in objects:
                hit_object = matched(obj["box"], detections, UPRIGHT, args.confidence)
                hit_class = matched(obj["box"], detections, (0,), args.confidence)
                key = (sequence, obj["track"])
                tracks[key]["object"].append((obj["distance"], hit_object))
                tracks[key]["class"].append((obj["distance"], hit_class))
                for low, high in BINS:
                    if low <= obj["distance"] < high:
                        name = f"{low}-{high}"
                        per_bin["object"][name][0] += hit_object
                        per_bin["object"][name][1] += 1
                        per_bin["class"][name][0] += hit_class
                        per_bin["class"][name][1] += 1
                        if obj["occluded"] == 0:
                            per_bin["object_unoccluded"][name][0] += hit_object
                            per_bin["object_unoccluded"][name][1] += 1

    approaching = {key: value for key, value in tracks.items()
                   if value["object"][0][0] >= args.min_start
                   and min(d for d, _ in value["object"]) < value["object"][0][0] - 5.0}
    ranges = {}
    for counter in ("object", "class"):
        found = [first_confirmed(value[counter]) for value in approaching.values()]
        ranges[counter] = {"tracks": len(found),
                           "never_confirmed": sum(f is None for f in found),
                           "range_m": summary([f for f in found if f is not None])}
    result = {
        "model": args.model, "coco": args.coco, "imgsz": args.imgsz,
        "confidence": args.confidence, "frames": frames_done,
        "pedestrian_tracks": len(tracks), "min_start_m": args.min_start,
        "approaching_tracks": len(approaching), "range": ranges,
        "recall_by_distance": {name: {b: {"recall": round(h / n, 3) if n else None, "boxes": n}
                                      for b, (h, n) in sorted(bins.items())}
                               for name, bins in per_bin.items()},
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
