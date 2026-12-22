#!/usr/bin/env python
"""Turn a KITTI object-detection split into one annotation file for zero-shot eval.

Why this exists
---------------
The project has never been evaluated on a real photograph. KITTI is the only
real dataset reachable from the server, and it is not in YOLO format: labels are
per-object text lines with 2D boxes, 3D location and difficulty flags, plus a
``DontCare`` region type that has no counterpart in ultralytics' validator.

This script reads ``training/label_2`` once and writes ``annotations.jsonl``:
one record per image with the five project classes, the ignore regions, the
longitudinal range (KITTI's z, metres) and the box height in pixels. No image is
copied or converted; the evaluator reads the original PNGs.

Class mapping (documented because it changes every number downstream):

    Car, Van            -> car        (2)
    Truck               -> truck      (3)
    Pedestrian,
    Person_sitting      -> pedestrian (0)
    Cyclist             -> cyclist    (1)
    Tram, Misc          -> ignore     (no project class)
    DontCare            -> ignore region (detections inside are not counted)

KITTI has no motorcycle class, so the fifth project class is simply not
measured here and must be said out loud in the report.

Usage:
    python scripts/prepare_kitti.py \
        --labels runs/<user>/kitti/training/label_2 \
        --images runs/<user>/kitti/training/image_2 \
        --out runs/<user>/kitti/annotations.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CLASS_OF = {
    "Car": 2,
    "Van": 2,
    "Truck": 3,
    "Pedestrian": 0,
    "Person_sitting": 0,
    "Cyclist": 1,
}
IGNORED_TYPES = {"Tram", "Misc"}


def parse_label(path: Path) -> tuple[list[dict], list[list[float]]]:
    """Returns (objects, dontcare_boxes) for one KITTI label file."""
    objects: list[dict] = []
    dontcare: list[list[float]] = []
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 15:
            continue
        kind = parts[0]
        try:
            truncated = int(float(parts[1]))
            occluded = int(float(parts[2]))
            x1, y1, x2, y2 = (float(value) for value in parts[4:8])
            # h, w, l are 3D dimensions; x, y, z is the location in camera
            # coordinates (z forward), rotation_y is the heading.
            z = float(parts[13])
        except ValueError:
            continue

        if kind == "DontCare":
            if x2 > x1 and y2 > y1:
                dontcare.append([x1, y1, x2, y2])
            continue
        if kind in IGNORED_TYPES:
            continue
        class_id = CLASS_OF.get(kind)
        if class_id is None:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        objects.append({
            "class_id": class_id,
            "type": kind,
            "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "height_px": round(y2 - y1, 2),
            "z_m": round(z, 2),
            "truncated": truncated,
            "occluded": occluded,
        })
    return objects, dontcare


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare KITTI labels for zero-shot eval")
    parser.add_argument("--labels", required=True, help="KITTI training/label_2 directory")
    parser.add_argument("--images", required=True, help="KITTI training/image_2 directory")
    parser.add_argument("--out", required=True, help="annotations.jsonl path")
    args = parser.parse_args(argv)

    labels = Path(args.labels)
    images = Path(args.images)
    if not labels.is_dir():
        raise SystemExit(f"label directory not found: {labels}")
    if not images.is_dir():
        raise SystemExit(f"image directory not found: {images}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    records = 0
    objects = 0
    missing_images = 0
    by_class: dict[int, int] = {}
    with out.open("w") as handle:
        for label_path in sorted(labels.glob("*.txt")):
            image_path = images / f"{label_path.stem}.png"
            if not image_path.exists():
                missing_images += 1
                continue
            boxes, dontcare = parse_label(label_path)
            for box in boxes:
                by_class[box["class_id"]] = by_class.get(box["class_id"], 0) + 1
            objects += len(boxes)
            handle.write(json.dumps({
                "image": str(image_path),
                "stem": label_path.stem,
                "objects": boxes,
                "dontcare": dontcare,
            }) + "\n")
            records += 1

    summary = {
        "images": records,
        "objects": objects,
        "missing_images": missing_images,
        "per_class": {str(key): value for key, value in sorted(by_class.items())},
        "output": str(out),
    }
    (out.parent / "prepare_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
