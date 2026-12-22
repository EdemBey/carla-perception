#!/usr/bin/env python
"""evaluate_jaad.py - does the detector see a real pedestrian before they cross?

JAAD is 346 dash-cam clips (30 fps, 1920x1080) of pedestrians in front of a
car, with a box per frame and, for pedestrians with behaviour annotations, the
frame at which they start to cross (``crossing_point``). It has no distances,
so it answers a question in time rather than metres: how long before a
pedestrian steps into the road does the detector confirm them?

For every pedestrian with crossing == 1 the clip is sampled at 10 Hz from the
pedestrian's first box to one second after the crossing point. The first
confirmation uses the closed loop's rule (two of the last three samples) and
the same two counters: "object" (pedestrian, cyclist or motorcycle box) and
"class" (pedestrian). Matching is IoU >= 0.3 at the closed loop's confidence.
Per-sample recall by box height and by time of day and weather is reported
for all annotated pedestrians in the sampled frames.

Usage:
    python scripts/evaluate_jaad.py --root runs/<user>/jaad \
        --model runs/<user>/train/pool_v8_yolo26s_s0/weights/best.pt \
        --imgsz 1280 --out runs/<user>/eval/jaad/pool_v8_1280.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate_real_tracks import UPRIGHT, first_confirmed_index, matched  # noqa: E402

FPS = 30
STEP = 3                     # 30 fps -> 10 Hz, the KITTI rate
HEIGHT_BINS = [(0, 50), (50, 100), (100, 200), (200, 2000)]


def load_video(annotations: Path, attributes: Path) -> dict:
    """Boxes per frame for every pedestrian, crossing points and conditions."""
    root = ET.parse(annotations).getroot()
    conditions = root.find("meta/task/video_attributes")
    boxes: dict[str, dict[int, dict]] = defaultdict(dict)
    for track in root.iter("track"):
        if track.get("label") not in ("pedestrian", "ped"):
            continue
        for box in track.iter("box"):
            if box.get("outside") == "1":
                continue
            pid = box.find("attribute[@name='id']").text
            occlusion = box.find("attribute[@name='occlusion']")
            boxes[pid][int(box.get("frame"))] = {
                "box": [float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")],
                "occluded": (occlusion.text if occlusion is not None else "none") != "none",
            }
    crossing = {}
    if attributes.exists():
        for ped in ET.parse(attributes).getroot().iter("pedestrian"):
            if ped.get("crossing") == "1" and int(ped.get("crossing_point", "-1")) >= 0:
                crossing[ped.get("id")] = int(ped.get("crossing_point"))
    return {
        "time_of_day": conditions.findtext("time_of_day", "unknown"),
        "weather": conditions.findtext("weather", "unknown"),
        "boxes": boxes,
        "crossing": crossing,
    }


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
    root = Path(args.root)
    ann_dir = next(root.glob("JAAD-*")) / "annotations"
    attr_dir = ann_dir.parent / "annotations_attributes"
    leads = {"object": [], "class": []}
    never = {"object": 0, "class": 0}
    recall = defaultdict(lambda: [0, 0])
    started = time.time()
    samples = 0
    for ann in sorted(ann_dir.glob("video_*.xml")):
        video = load_video(ann, attr_dir / f"{ann.stem}_attributes.xml")
        if not video["crossing"]:
            continue
        # Frames needed: each crossing pedestrian's track up to 1 s past the crossing.
        wanted: set[int] = set()
        for pid, cross in video["crossing"].items():
            frames = sorted(f for f in video["boxes"].get(pid, {}) if f <= cross + FPS)
            if frames:
                wanted.update(range(frames[0], frames[-1] + 1, STEP))
        capture = cv2.VideoCapture(str(root / "JAAD_clips" / f"{ann.stem}.mp4"))
        detections_at: dict[int, list] = {}
        frame_id = 0
        last = max(wanted) if wanted else -1
        while frame_id <= last:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_id in wanted:
                detections_at[frame_id] = detector.detect(frame)
                samples += 1
            frame_id += 1
        capture.release()

        condition = f"{video['time_of_day']}/{video['weather']}"
        for frame_id, detections in detections_at.items():
            for pid, track in video["boxes"].items():
                obj = track.get(frame_id)
                if obj is None or obj["occluded"]:
                    continue
                height = obj["box"][3] - obj["box"][1]
                hit = matched(obj["box"], detections, UPRIGHT, args.confidence)
                for low, high in HEIGHT_BINS:
                    if low <= height < high:
                        recall[f"height {low}-{high} px"][0] += hit
                        recall[f"height {low}-{high} px"][1] += 1
                recall[condition][0] += hit
                recall[condition][1] += 1

        for pid, cross in video["crossing"].items():
            track = video["boxes"].get(pid, {})
            frames = [f for f in sorted(detections_at) if f in track and f <= cross + FPS]
            for counter, classes in (("object", UPRIGHT), ("class", (0,))):
                history = [((cross - f) / FPS,
                            matched(track[f]["box"], detections_at[f], classes, args.confidence))
                           for f in frames]
                index = first_confirmed_index([flag for _, flag in history])
                if index is None:
                    never[counter] += 1
                else:
                    leads[counter].append(history[index][0])

    def lead_summary(values: list[float]) -> dict:
        if not values:
            return {"n": 0}
        return {"n": len(values), "median_s": round(statistics.median(values), 2),
                "share_at_least_1s": round(sum(v >= 1.0 for v in values) / len(values), 3),
                "share_after_crossing_start": round(sum(v < 0 for v in values) / len(values), 3)}

    result = {
        "model": args.model, "coco": args.coco, "imgsz": args.imgsz,
        "confidence": args.confidence, "samples": samples,
        "crossing_pedestrians": len(leads["object"]) + never["object"],
        "lead_before_crossing": {c: {"never_confirmed": never[c], **lead_summary(leads[c])}
                                 for c in leads},
        "recall_unoccluded": {k: {"recall": round(h / n, 3), "boxes": n}
                              for k, (h, n) in sorted(recall.items()) if n},
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
