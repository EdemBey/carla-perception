#!/usr/bin/env python
"""evaluate_acdc.py - pedestrian detection on real fog, night, rain and snow.

ACDC (Adverse Conditions Dataset with Correspondences) provides 406 annotated
validation images: 100 fog, 106 night, 100 rain, 100 snow, with COCO-format
boxes. It is the only real set here that carries fog, and BDD's fog slice is
13 images, so this is where the fog claim has to be tested.

The images are 1920x1080; AP is VOC all-point at IoU 0.5, recall is at the
closed loop's confidence (0.25) and IoU 0.3. ACDC detection annotations carry
no occlusion flag, so recall is over every annotated pedestrian except
``iscrowd`` regions.

Usage:
    python scripts/evaluate_acdc.py --root data/datasets/acdc \
        --model runs/stud-edem/train/pool_v7_yolo26s_s0/weights/best.pt \
        --imgsz 1280 --out runs/stud-edem/eval/acdc/pool_v7_1280.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_kitti import average_precision, greedy_match  # noqa: E402

PERSON_CATEGORY = 24
HEIGHT_BINS = [(0, 40), (40, 80), (80, 160), (160, 2000)]
CONDITIONS = ("fog", "night", "rain", "snow")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/datasets/acdc")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--coco", action="store_true")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def load_condition(root: Path, condition: str, split: str) -> list[dict]:
    path = (root / "gt_detection" / "gt_detection" / condition /
            f"instancesonly_{condition}_{split}_gt_detection.json")
    data = json.loads(path.read_text())
    by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        if annotation["category_id"] != PERSON_CATEGORY or annotation.get("iscrowd"):
            continue
        x, y, width, height = annotation["bbox"]
        by_image[annotation["image_id"]].append(
            {"box": [x, y, x + width, y + height]})
    frames = []
    for image in data["images"]:
        frames.append({"file_name": image["file_name"],
                       "pedestrians": by_image.get(image["id"], [])})
    return frames


def main() -> int:
    args = parse_args()
    import cv2

    from perception.detector import COCO_TO_PROJECT, Detector

    detector = Detector(args.model, device=args.device, confidence=0.05,
                        image_size=args.imgsz,
                        class_map=COCO_TO_PROJECT if args.coco else None)
    root = Path(args.root)
    started = time.time()
    conditions = [name.strip() for name in args.conditions.split(",") if name.strip()]

    summary: dict[str, dict] = {}
    height_recall: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for condition in conditions:
        frames = load_condition(root, condition, args.split)
        if args.limit:
            frames = frames[: args.limit]
        ap_records: list[tuple[float, bool]] = []
        positives = 0
        recall = [0, 0]
        seen = 0
        missing = 0
        for frame in frames:
            image_path = root / "rgb_anon" / frame["file_name"]
            image = cv2.imread(str(image_path))
            if image is None:
                missing += 1
                continue
            seen += 1
            boxes = [box for box in detector.detect(image) if box.class_id == 0]
            detections = [([b.x1, b.y1, b.x2, b.y2], b.confidence) for b in boxes]
            is_tp, _ = greedy_match(detections, frame["pedestrians"], 0.5)
            deployed = [d for d in detections if d[1] >= args.confidence]
            _, matched = greedy_match(deployed, frame["pedestrians"], 0.3)
            positives += len(frame["pedestrians"])
            ap_records.extend((conf, flag) for (_, conf), flag in zip(detections, is_tp))
            for pedestrian, hit in zip(frame["pedestrians"], matched):
                recall[0] += hit is not None
                recall[1] += 1
                height = pedestrian["box"][3] - pedestrian["box"][1]
                for low, high in HEIGHT_BINS:
                    if low <= height < high:
                        height_recall[f"{condition} {low}-{high}"][0] += hit is not None
                        height_recall[f"{condition} {low}-{high}"][1] += 1
        ap = average_precision(ap_records, positives)
        summary[condition] = {
            "images": seen,
            "missing_images": missing,
            "pedestrians": positives,
            "ap50": None if ap is None else round(ap, 4),
            "recall": round(recall[0] / recall[1], 3) if recall[1] else None,
            "matched": recall[1],
        }
        print(condition, summary[condition], flush=True)

    result = {
        "model": args.model,
        "coco": args.coco,
        "imgsz": args.imgsz,
        "confidence": args.confidence,
        "split": args.split,
        "conditions": summary,
        "recall_by_height": {
            key: {"recall": round(hit / total, 3), "boxes": total}
            for key, (hit, total) in sorted(height_recall.items()) if total
        },
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
