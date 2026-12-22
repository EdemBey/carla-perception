#!/usr/bin/env python
"""evaluate_bdd.py - pedestrian detection on real dash-cam images by weather.

BDD100K tags every image with its weather (clear, overcast, partly cloudy,
rainy, snowy, foggy) and time of day, which makes it the one real dataset here
that covers rain and fog at scale. It has 2D boxes only, so this script reports
detection quality per condition rather than distance: pedestrian AP50 (VOC
all-point, IoU 0.5) and recall at the closed loop's confidence and IoU 0.3,
on the validation split, overall, per weather, per time of day and per box
height.

Usage:
    python scripts/evaluate_bdd.py --root runs/<user>/bdd100k \
        --model runs/<user>/train/pool_v8_yolo26s_s0/weights/best.pt \
        --imgsz 1280 --out runs/<user>/eval/bdd/pool_v8_1280.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate_kitti import average_precision, greedy_match  # noqa: E402

HEIGHT_BINS = [(0, 30), (30, 60), (60, 120), (120, 2000)]


def load_frames(labels: Path) -> list[dict]:
    """Validation frames with their pedestrian boxes and conditions."""
    frames = []
    for frame in json.loads(labels.read_text()):
        attributes = frame.get("attributes") or {}
        pedestrians = [
            {"box": [box["box2d"][k] for k in ("x1", "y1", "x2", "y2")],
             "occluded": bool((box.get("attributes") or {}).get("occluded", False))}
            for box in frame.get("labels") or []
            if box.get("category") == "pedestrian" and "box2d" in box
        ]
        frames.append({"name": frame["name"], "weather": attributes.get("weather", "undefined"),
                       "timeofday": attributes.get("timeofday", "undefined"),
                       "pedestrians": pedestrians})
    return frames


def groups_of(frame: dict) -> list[str]:
    return ["all", f"weather {frame['weather']}", f"time {frame['timeofday']}",
            f"{frame['timeofday']}/{frame['weather']}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--coco", action="store_true")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import cv2

    from perception.detector import COCO_TO_PROJECT, Detector

    detector = Detector(args.model, device=args.device, confidence=0.05,
                        image_size=args.imgsz,
                        class_map=COCO_TO_PROJECT if args.coco else None)
    root = Path(args.root) / "bdd100k"
    frames = load_frames(root / "labels" / "det_20" / "det_val.json")
    ap_records: dict[str, list] = defaultdict(list)
    positives: dict[str, int] = defaultdict(int)
    recall: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    images: dict[str, int] = defaultdict(int)
    started = time.time()
    for frame in frames:
        image = cv2.imread(str(root / "images" / "100k" / "val" / frame["name"]))
        if image is None:
            continue
        boxes = [b for b in detector.detect(image) if b.class_id == 0]
        dets = [([b.x1, b.y1, b.x2, b.y2], b.confidence) for b in boxes]
        is_tp, _ = greedy_match(dets, frame["pedestrians"], 0.5)
        deployed = [d for d in dets if d[1] >= args.confidence]
        _, matched_03 = greedy_match(deployed, frame["pedestrians"], 0.3)
        for group in groups_of(frame):
            images[group] += 1
            positives[group] += len(frame["pedestrians"])
            ap_records[group].extend((conf, flag) for (_, conf), flag in zip(dets, is_tp))
            for ped, hit in zip(frame["pedestrians"], matched_03):
                if ped["occluded"]:
                    continue
                recall[group][0] += hit is not None
                recall[group][1] += 1
        for ped, hit in zip(frame["pedestrians"], matched_03):
            if ped["occluded"]:
                continue
            height = ped["box"][3] - ped["box"][1]
            for low, high in HEIGHT_BINS:
                if low <= height < high:
                    recall[f"height {low}-{high} px"][0] += hit is not None
                    recall[f"height {low}-{high} px"][1] += 1

    result = {
        "model": args.model, "coco": args.coco, "imgsz": args.imgsz,
        "confidence": args.confidence,
        "groups": {
            group: {"images": images[group], "pedestrians": positives[group],
                    "ap50": (round(ap, 4) if (ap := average_precision(ap_records[group],
                                                                       positives[group])) is not None else None),
                    "recall_unoccluded": (round(recall[group][0] / recall[group][1], 3)
                                          if recall[group][1] else None),
                    "unoccluded": recall[group][1]}
            for group in sorted(images)
        },
        "recall_by_height": {k: {"recall": round(h / n, 3), "boxes": n}
                             for k, (h, n) in sorted(recall.items()) if k.startswith("height") and n},
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
