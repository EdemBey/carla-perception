#!/usr/bin/env python
"""evaluate_facet.py - zero-shot person detection on real photographs (FACET).

FACET is an evaluation-only benchmark: 31,702 photographs with 49,551 annotated
people, plus attributes per person. The licence allows evaluation and forbids
training, which is exactly what this script does: it runs a checkpoint that was
trained in CARLA, with no fine-tuning, and measures how much of the detector
survives the move to real photographs.

Reported, all at IoU 0.5 against the FACET person boxes:

  * AP50 over the person class, all images;
  * recall at the operating confidence of the braking policy (0.45);
  * recall by box height in pixels, because the argument in the report is that
    small people are the ones that disappear;
  * recall by lighting attribute from the CSV, which is the FACET analogue of the
    weather axis in CARLA.

Usage:
    .venv/bin/python scripts/evaluate_facet.py \
        --annotations /srv/carla/carla-project/datasets/facet/ann/annotations \
        --images /srv/carla/carla-project/datasets/facet/imgs \
        --model runs/<user>/train/pool_v7_yolo26s_s0/weights/best.pt \
        --out runs/<user>/facet --limit 0 --device cuda:1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

PEDESTRIAN = 0
PERSON_LIKE = {0, 1, 4}          # pedestrian, cyclist, motorcycle
HEIGHT_BUCKETS = [(0, 60), (60, 120), (120, 250), (250, 400), (400, 10000)]


def iou(box, other) -> float:
    x1, y1 = max(box[0], other[0]), max(box[1], other[1])
    x2, y2 = min(box[2], other[2]), min(box[3], other[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1]) + (other[2] - other[0]) * (other[3] - other[1]) - inter
    return inter / area if area > 0 else 0.0


def match(dets, gts, threshold=0.5):
    """Greedy one-to-one match, detections in descending confidence."""
    used = [False] * len(gts)
    matched = []
    for conf, box in sorted(dets, key=lambda d: -d[0]):
        best, best_iou = -1, threshold
        for index, gt in enumerate(gts):
            if used[index]:
                continue
            score = iou(box, gt)
            if score >= best_iou:
                best, best_iou = index, score
        if best >= 0:
            used[best] = True
        matched.append((conf, best))
    return matched


def load_annotations(ann_dir: Path) -> tuple[dict, dict]:
    data = json.loads((ann_dir / "coco_boxes.json").read_text())
    by_image: dict[str, list[list[float]]] = defaultdict(list)
    size: dict[int, tuple[int, int]] = {}
    name_of: dict[int, str] = {}
    for image in data["images"]:
        name_of[image["id"]] = image["file_name"]
        size[image["id"]] = (image["width"], image["height"])
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        by_image[name_of[ann["image_id"]]].append([x, y, x + w, y + h])

    lighting: dict[tuple[str, int], str] = {}
    csv_path = ann_dir / "annotations.csv"
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                box = json.loads(row["bounding_box"]) if row.get("bounding_box") else None
                if not box:
                    continue
                for level in ("underexposed", "dimly_lit", "well_lit", "overexposed"):
                    if row.get(f"lighting_{level}") in ("1", "1.0"):
                        lighting[(row["filename"], int(box["y"]))] = level
                        break
    return {"by_image": by_image, "size": size, "lighting": lighting}, data


def index_images(root: Path) -> dict[str, Path]:
    index = {}
    for path in root.rglob("sa_*.jpg"):
        index[path.name] = path
    return index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--person-like", action="store_true",
                        help="also accept cyclist and motorcycle detections as a person")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0,
                        help="evaluate a random sample of this many images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iou-thr", type=float, default=0.5)
    args = parser.parse_args()

    from ultralytics import YOLO

    ann, _ = load_annotations(Path(args.annotations))
    images = index_images(Path(args.images))
    names = sorted(n for n in ann["by_image"] if n in images)
    if args.limit:
        names = names[: args.limit]
    if args.sample:
        import random
        random.Random(args.seed).shuffle(names)
        names = sorted(names[: args.sample])
    if not names:
        print("no images matched the annotation file", file=sys.stderr)
        return 1
    print(f"images: {len(names)} (annotated {len(ann['by_image'])}, on disk {len(images)})")

    accepted = PERSON_LIKE if args.person_like else {PEDESTRIAN}
    model = YOLO(args.model)

    total_gt = 0
    per_bucket_total = defaultdict(int)
    per_bucket_hit = defaultdict(int)
    per_light_total = defaultdict(int)
    per_light_hit = defaultdict(int)
    scored = []          # (conf, is_true_positive) for the AP curve

    for count, name in enumerate(names, 1):
        result = model.predict(str(images[name]), imgsz=args.imgsz, conf=0.01,
                               iou=0.7, max_det=100, device=args.device, verbose=False)[0]
        height_px = result.orig_shape[0]
        gts = ann["by_image"][name]
        dets = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(),
                                       boxes.conf.cpu().numpy(),
                                       boxes.cls.cpu().numpy().astype(int)):
                if int(cls) in accepted:
                    dets.append((float(conf), [float(v) for v in xyxy]))
        matched = match(dets, gts, threshold=args.iou_thr)
        hit = {gt for conf, gt in matched if gt >= 0 and conf >= args.conf}
        total_gt += len(gts)
        for conf, gt in matched:
            scored.append((conf, gt >= 0))
        for index, gt in enumerate(gts):
            h = gt[3] - gt[1]
            for low, high in HEIGHT_BUCKETS:
                if low <= h < high:
                    per_bucket_total[(low, high)] += 1
                    if index in hit:
                        per_bucket_hit[(low, high)] += 1
                    break
            level = ann["lighting"].get((name, int(gt[1])))
            if level:
                per_light_total[level] += 1
                if index in hit:
                    per_light_hit[level] += 1
        if count % 500 == 0:
            print(f"{count}/{len(names)}", flush=True)

    # AP50, all points, on the concatenated ranking.
    scored.sort(key=lambda row: -row[0])
    tp = fp = 0
    precisions, recalls = [], []
    for conf, is_tp in scored:
        tp += int(is_tp)
        fp += int(not is_tp)
        precisions.append(tp / (tp + fp))
        recalls.append(tp / total_gt if total_gt else 0.0)
    ap50 = 0.0
    for i in range(1, len(recalls)):
        ap50 += max(0.0, recalls[i] - recalls[i - 1]) * precisions[i]

    at_conf = sum(1 for conf, is_tp in scored if conf >= args.conf and is_tp)
    payload = {
        "model": args.model,
        "imgsz": args.imgsz,
        "images": len(names),
        "sample": args.sample or args.limit or len(names),
        "seed": args.seed,
        "people": total_gt,
        "ap50": round(ap50, 4),
        "recall_at_conf": round(at_conf / total_gt, 4) if total_gt else None,
        "conf": args.conf,
        "iou_threshold": args.iou_thr,
        "accepts": sorted(accepted),
        "by_height_px": [
            {"low": low, "high": high, "n": per_bucket_total[(low, high)],
             "recall": round(per_bucket_hit[(low, high)] / per_bucket_total[(low, high)], 4)
             if per_bucket_total[(low, high)] else None}
            for low, high in HEIGHT_BUCKETS
        ],
        "by_lighting": [
            {"level": level, "n": per_light_total[level],
             "recall": round(per_light_hit[level] / per_light_total[level], 4)
             if per_light_total[level] else None}
            for level in sorted(per_light_total)
        ],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "facet_metrics.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ("images", "people", "ap50", "recall_at_conf")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
