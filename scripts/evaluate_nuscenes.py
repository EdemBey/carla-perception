#!/usr/bin/env python
"""evaluate_nuscenes.py - pedestrian recall by distance on real nuScenes frames.

nuScenes (CC BY-NC-SA 4.0) has 3D boxes in rain and at night, which KITTI and
JAAD lack. This script reads its JSON tables directly (the devkit is not in the
fixed environment), projects every pedestrian box into the front camera of each
annotated keyframe (2 Hz), and scores the detector against the projected 2D box
at IoU >= 0.3, as for KITTI tracking. Recall is reported by distance band and by
condition, taken from the scene description (night, rain, otherwise day).

Per-track first confirmation uses the closed loop's two-of-three rule, but at
2 Hz that is a one-second rule, so it is reported only as a secondary number.

Usage:
    python scripts/evaluate_nuscenes.py --root runs/<user>/nuscenes --version v1.0-mini \
        --model runs/<user>/train/pool_v8_yolo26s_s0/weights/best.pt \
        --imgsz 1280 --out runs/<user>/eval/nuscenes/pool_v8_1280.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate_real_tracks import BINS, UPRIGHT, first_confirmed, matched  # noqa: E402

CAMERA = "CAM_FRONT"
VISIBLE = {"3", "4"}          # nuScenes visibility: 60-80% and 80-100% visible


def quaternion_matrix(q: list[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def box_corners(center: list[float], size: list[float], rotation: list[float]) -> np.ndarray:
    """8 corners (3x8) of a nuScenes box in global coordinates (size = w, l, h)."""
    w, l, h = size
    x = l / 2 * np.array([1, 1, 1, 1, -1, -1, -1, -1])
    y = w / 2 * np.array([1, -1, -1, 1, 1, -1, -1, 1])
    z = h / 2 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
    return quaternion_matrix(rotation) @ np.vstack([x, y, z]) + np.array(center).reshape(3, 1)


def to_camera(points: np.ndarray, ego_pose: dict, sensor: dict) -> np.ndarray:
    """Global -> ego -> camera frame."""
    p = quaternion_matrix(ego_pose["rotation"]).T @ (points - np.array(ego_pose["translation"]).reshape(3, 1))
    return quaternion_matrix(sensor["rotation"]).T @ (p - np.array(sensor["translation"]).reshape(3, 1))


def project_box(corners_cam: np.ndarray, intrinsic: np.ndarray, width: int, height: int
                ) -> list[float] | None:
    if (corners_cam[2] <= 0.1).any():
        return None
    uv = intrinsic @ corners_cam
    uv = uv[:2] / uv[2]
    x1, y1 = max(0.0, uv[0].min()), max(0.0, uv[1].min())
    x2, y2 = min(float(width), uv[0].max()), min(float(height), uv[1].max())
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def condition_of(description: str) -> str:
    text = description.lower()
    if "night" in text:
        return "night"
    if "rain" in text:
        return "rain"
    return "day"


def load_frames(root: Path, version: str) -> list[dict]:
    """Front-camera keyframes with their projected pedestrian boxes."""
    table = lambda name: json.loads((root / version / f"{name}.json").read_text())  # noqa: E731
    by_token = lambda rows: {row["token"]: row for row in rows}  # noqa: E731
    scenes = by_token(table("scene"))
    samples = by_token(table("sample"))
    sensors = by_token(table("calibrated_sensor"))
    poses = by_token(table("ego_pose"))
    channel = {row["token"]: row["channel"] for row in table("sensor")}
    instances = by_token(table("instance"))
    categories = {row["token"]: row["name"] for row in table("category")}
    annotations = defaultdict(list)
    for ann in table("sample_annotation"):
        if categories[instances[ann["instance_token"]]["category_token"]].startswith("human.pedestrian"):
            annotations[ann["sample_token"]].append(ann)
    frames = []
    for data in table("sample_data"):
        sensor = sensors[data["calibrated_sensor_token"]]
        if not data["is_key_frame"] or channel[sensor["sensor_token"]] != CAMERA:
            continue
        sample = samples[data["sample_token"]]
        pose = poses[data["ego_pose_token"]]
        intrinsic = np.array(sensor["camera_intrinsic"])
        objects = []
        for ann in annotations.get(sample["token"], []):
            corners = to_camera(box_corners(ann["translation"], ann["size"], ann["rotation"]), pose, sensor)
            box = project_box(corners, intrinsic, data["width"], data["height"])
            if box is None:
                continue
            centre = to_camera(np.array(ann["translation"]).reshape(3, 1), pose, sensor)
            objects.append({"track": ann["instance_token"], "box": box,
                            "distance": float(np.hypot(centre[0, 0], centre[2, 0])),
                            "visible": ann["visibility_token"] in VISIBLE})
        frames.append({"image": str(root / data["filename"]), "timestamp": data["timestamp"],
                       "condition": condition_of(scenes[sample["scene_token"]]["description"]),
                       "objects": objects})
    return sorted(frames, key=lambda f: f["timestamp"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--version", default="v1.0-mini")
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
    frames = load_frames(Path(args.root), args.version)
    recall = defaultdict(lambda: [0, 0])
    tracks: dict[str, list] = defaultdict(list)
    started = time.time()
    for frame in frames:
        if not frame["objects"]:
            continue
        image = cv2.imread(frame["image"])
        if image is None:
            continue
        detections = detector.detect(image)
        for obj in frame["objects"]:
            hit = matched(obj["box"], detections, UPRIGHT, args.confidence)
            hit_class = matched(obj["box"], detections, (0,), args.confidence)
            tracks[obj["track"]].append((obj["distance"], hit))
            if not obj["visible"]:
                continue
            for low, high in BINS:
                if low <= obj["distance"] < high:
                    for key in (f"{frame['condition']} {low}-{high} m", f"all {low}-{high} m"):
                        recall[key][0] += hit
                        recall[key][1] += 1
                    recall[f"class {low}-{high} m"][0] += hit_class
                    recall[f"class {low}-{high} m"][1] += 1
            recall[f"{frame['condition']} all"][0] += hit
            recall[f"{frame['condition']} all"][1] += 1

    first = [first_confirmed(history) for history in tracks.values()
             if history[0][0] >= 20.0 and min(d for d, _ in history) < history[0][0] - 5.0]
    found = sorted(f for f in first if f is not None)
    result = {
        "model": args.model, "coco": args.coco, "imgsz": args.imgsz,
        "confidence": args.confidence, "frames": len(frames),
        "conditions": {c: sum(1 for f in frames if f["condition"] == c) for c in ("day", "night", "rain")},
        "recall_visible": {k: {"recall": round(h / n, 3), "boxes": n}
                           for k, (h, n) in sorted(recall.items()) if n},
        "approaching_tracks_2hz": {"tracks": len(first), "never_confirmed": len(first) - len(found),
                                   "median_m": round(statistics.median(found), 2) if found else None},
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
