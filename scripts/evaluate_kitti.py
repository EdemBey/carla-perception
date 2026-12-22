#!/usr/bin/env python
"""Zero-shot evaluation on real photographs (KITTI object detection).

What this answers
-----------------
Every detector number in the report comes from CARLA. This script measures the
same checkpoint on real images, without fine-tuning, so the sim-to-real gap is
stated instead of assumed.

Why a custom evaluator instead of model.val
-------------------------------------------
KITTI is not YOLO: it has ``DontCare`` regions (detections inside them must not
count as false positives) and its ground-truth boxes are tight 2D boxes, while
the CARLA labels are projections of 3D boxes and are systematically larger.
Using ultralytics' validator would (a) count every DontCare hit as an error and
(b) make IoU 0.5 look worse for a reason that is labelling, not perception. So
the matching is done here, twice: at IoU 0.5 (standard) and IoU 0.3 (tolerant to
the box-convention difference). Both are reported; neither is hidden.

Metrics
-------
* AP50 per class, all-point interpolation, at IoU 0.5 and 0.3;
* recall at the deployed confidence 0.45, overall and for pedestrians by
  longitudinal range (KITTI z: 0-12, 12-25, >25 m) and by box height in pixels;
* recall for unoccluded pedestrians only (occluded == 0), because a detector
  cannot be blamed for a person behind a car.

Usage:
    python scripts/evaluate_kitti.py \
        --annotations runs/<user>/kitti/annotations.jsonl \
        --model runs/<user>/train/v7_yolo26s/weights/best.pt \
        --imgsz 1280 --out runs/<user>/eval/kitti_v7
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# cv2 and the detector backend are imported inside main(): this module is
# imported by the unit tests, which run without the simulator stack.

CLASS_NAMES = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}
Z_BANDS = [(0.0, 12.0, "0-12 m"), (12.0, 25.0, "12-25 m"), (25.0, 1e9, ">25 m")]
PX_BANDS = [(0.0, 25.0, "<25 px"), (25.0, 50.0, "25-50 px"),
            (50.0, 100.0, "50-100 px"), (100.0, 1e9, ">100 px")]
IOU_THRESHOLDS = (0.5, 0.3)


def iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def in_regions(box: list[float], regions: list[list[float]]) -> bool:
    """True when the box centre lies inside a DontCare region."""
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    for region in regions:
        if region[0] <= cx <= region[2] and region[1] <= cy <= region[3]:
            return True
    return False


def load_annotations(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def greedy_match(dets: list[tuple[list[float], float]],
                 gts: list[dict], thr: float) -> tuple[list[bool], list[float | None]]:
    """Returns (is_tp per detection, matched confidence per GT or None).

    Detections are consumed in confidence order; each one takes the best
    unmatched ground truth of the same class above the IoU threshold. This is
    the VOC/KITTI convention and keeps the AP comparable to published numbers.
    """
    order = sorted(range(len(dets)), key=lambda index: -dets[index][1])
    matched_gt = [None] * len(gts)
    is_tp = [False] * len(dets)
    for det_index in order:
        det_box, det_conf = dets[det_index]
        best = -1
        best_iou = thr
        for gt_index, gt in enumerate(gts):
            if matched_gt[gt_index] is not None:
                continue
            score = iou(det_box, gt["box"])
            if score >= best_iou:
                best_iou = score
                best = gt_index
        if best >= 0:
            is_tp[det_index] = True
            matched_gt[best] = det_conf
    return is_tp, matched_gt


def average_precision(records: list[tuple[float, bool]], npos: int) -> float | None:
    if npos == 0:
        return None
    if not records:
        return 0.0
    records.sort(key=lambda item: -item[0])
    tp = np.cumsum([1.0 if flag else 0.0 for _, flag in records])
    fp = np.cumsum([0.0 if flag else 1.0 for _, flag in records])
    recall = tp / npos
    precision = tp / np.maximum(tp + fp, 1e-9)
    # All-point interpolation: make precision monotone, then integrate.
    for index in range(len(precision) - 1, 0, -1):
        precision[index - 1] = max(precision[index - 1], precision[index])
    recall = np.concatenate(([0.0], recall))
    precision = np.concatenate(([1.0], precision))
    return float(np.sum(np.diff(recall) * precision[1:]))


def band_name(value: float, bands: list[tuple[float, float, str]]) -> str:
    for low, high, name in bands:
        if low <= value < high:
            return name
    return bands[-1][2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-shot KITTI evaluation")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.05,
                        help="low floor so the PR curve is populated")
    parser.add_argument("--deployed", type=float, default=0.45,
                        help="confidence the braking policy uses")
    parser.add_argument("--coco", action="store_true",
                        help="model emits COCO ids; map them to the project's five")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args(argv)

    import cv2  # imported here so the unit tests can import this module

    from perception.detector import COCO_TO_PROJECT, Detector

    records = load_annotations(Path(args.annotations))
    if args.max_images:
        records = records[: args.max_images]

    detector = Detector(
        args.model,
        device=args.device,
        confidence=args.confidence,
        image_size=args.imgsz,
        class_map=COCO_TO_PROJECT if args.coco else None,
    )

    # Per IoU threshold: AP records and per-GT match results.
    ap_records: dict[float, dict[int, list[tuple[float, bool]]]] = {
        thr: defaultdict(list) for thr in IOU_THRESHOLDS
    }
    gts_by_class: dict[int, int] = defaultdict(int)
    gt_results: dict[float, list[dict]] = {thr: [] for thr in IOU_THRESHOLDS}

    started = time.time()
    for index, record in enumerate(records, start=1):
        frame = cv2.imread(record["image"])
        if frame is None:
            continue
        boxes = detector.detect(frame)
        dets_by_class: dict[int, list[tuple[list[float], float]]] = defaultdict(list)
        for box in boxes:
            det = [box.x1, box.y1, box.x2, box.y2]
            if in_regions(det, record["dontcare"]):
                continue          # ignore region: neither TP nor FP
            dets_by_class[box.class_id].append((det, box.confidence))

        gts_by_class_local: dict[int, list[dict]] = defaultdict(list)
        for obj in record["objects"]:
            gts_by_class[obj["class_id"]] += 1
            gts_by_class_local[obj["class_id"]].append(obj)

        for class_id in set(dets_by_class) | set(gts_by_class_local):
            dets = dets_by_class.get(class_id, [])
            gts = gts_by_class_local.get(class_id, [])
            for thr in IOU_THRESHOLDS:
                is_tp, matched = greedy_match(dets, gts, thr)
                for (_, conf), flag in zip(dets, is_tp):
                    ap_records[thr][class_id].append((conf, flag))
                for obj, conf in zip(gts, matched):
                    gt_results[thr].append({
                        "class_id": class_id,
                        "matched_conf": conf,
                        "z_m": obj["z_m"],
                        "height_px": obj["height_px"],
                        "occluded": obj["occluded"],
                    })
        if index % 500 == 0:
            print(f"  {index}/{len(records)} images, {time.time() - started:.0f} s",
                  file=sys.stderr)

    metrics: dict = {
        "model": str(args.model),
        "annotations": str(args.annotations),
        "images": len(records),
        "imgsz": args.imgsz,
        "coco_class_map": bool(args.coco),
        "deployed_confidence": args.deployed,
        "ground_truth_per_class": {CLASS_NAMES[key]: value
                                   for key, value in sorted(gts_by_class.items())},
        "ap50": {},
        "recall_at_deployed": {},
        "pedestrian": {},
        "elapsed_s": round(time.time() - started, 1),
    }

    for thr in IOU_THRESHOLDS:
        key = f"iou_{thr:.1f}"
        metrics["ap50"][key] = {
            CLASS_NAMES[class_id]: (None if average_precision(ap_records[thr][class_id],
                                                              gts_by_class[class_id]) is None
                                    else round(average_precision(ap_records[thr][class_id],
                                                                 gts_by_class[class_id]), 4))
            for class_id in sorted(gts_by_class)
        }
        recall = {}
        for class_id in sorted(gts_by_class):
            entries = [row for row in gt_results[thr] if row["class_id"] == class_id]
            hit = sum(1 for row in entries
                      if row["matched_conf"] is not None
                      and row["matched_conf"] >= args.deployed)
            recall[CLASS_NAMES[class_id]] = round(hit / len(entries), 4) if entries else None
        metrics["recall_at_deployed"][key] = recall

        ped = [row for row in gt_results[thr] if row["class_id"] == 0]
        by_z: dict[str, dict] = {}
        for low, high, name in Z_BANDS:
            rows = [row for row in ped if low <= row["z_m"] < high]
            hit = sum(1 for row in rows
                      if row["matched_conf"] is not None
                      and row["matched_conf"] >= args.deployed)
            by_z[name] = {"objects": len(rows),
                          "recall": round(hit / len(rows), 4) if rows else None}
        by_px: dict[str, dict] = {}
        for low, high, name in PX_BANDS:
            rows = [row for row in ped if low <= row["height_px"] < high]
            hit = sum(1 for row in rows
                      if row["matched_conf"] is not None
                      and row["matched_conf"] >= args.deployed)
            by_px[name] = {"objects": len(rows),
                           "recall": round(hit / len(rows), 4) if rows else None}
        unoccluded = [row for row in ped if row["occluded"] == 0]
        hit = sum(1 for row in unoccluded
                  if row["matched_conf"] is not None
                  and row["matched_conf"] >= args.deployed)
        metrics["pedestrian"][key] = {
            "by_range": by_z,
            "by_height_px": by_px,
            "unoccluded": {"objects": len(unoccluded),
                           "recall": round(hit / len(unoccluded), 4) if unoccluded else None},
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        "# KITTI zero-shot evaluation",
        "",
        f"model: `{args.model}`  ",
        f"images: {metrics['images']}, imgsz {args.imgsz}, "
        f"deployed confidence {args.deployed}, coco map: {metrics['coco_class_map']}",
        "",
        "| class | GT objects | AP50 (IoU .5) | AP50 (IoU .3) | recall @ "
        f"{args.deployed} (IoU .5) | recall @ {args.deployed} (IoU .3) |",
        "|---|---|---|---|---|---|",
    ]
    for name in [CLASS_NAMES[i] for i in sorted(gts_by_class)]:
        lines.append(
            f"| {name} | {metrics['ground_truth_per_class'].get(name, 0)} | "
            f"{metrics['ap50']['iou_0.5'].get(name)} | "
            f"{metrics['ap50']['iou_0.3'].get(name)} | "
            f"{metrics['recall_at_deployed']['iou_0.5'].get(name)} | "
            f"{metrics['recall_at_deployed']['iou_0.3'].get(name)} |")
    lines += ["", "## Pedestrian recall", "",
              "| band | objects | recall (IoU .5) |", "|---|---|---|"]
    ped = metrics["pedestrian"]["iou_0.5"]
    for name, block in list(ped["by_range"].items()) + list(ped["by_height_px"].items()):
        lines.append(f"| {name} | {block['objects']} | {block['recall']} |")
    lines.append(f"| unoccluded | {ped['unoccluded']['objects']} | "
                 f"{ped['unoccluded']['recall']} |")
    lines += ["", "Motorcycle is not a KITTI class and is not measured here.", ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
