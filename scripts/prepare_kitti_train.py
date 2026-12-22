#!/usr/bin/env python
"""Turn KITTI into a YOLO training set with a contiguous block split.

Why the split is contiguous
---------------------------
KITTI object-detection frames are numbered in capture order and consecutive
frames are near-duplicates. A random split puts the same second of video on
both sides of the boundary and inflates every metric. The images carry no drive
id, so the split is drawn on contiguous index blocks, with a buffer of frames
dropped at each boundary. This reduces near-duplicate leakage; it does not
eliminate it, and the report must say so.

Split: 70% train, 15% val, 15% test in index order. ``test`` is also written as
``annotations_test.jsonl`` in the format ``evaluate_kitti.py`` reads, so it never
takes part in model selection.

Class mapping is the same as prepare_kitti.py:
    Car, Van -> car; Truck -> truck; Pedestrian, Person_sitting -> pedestrian;
    Cyclist -> cyclist; Tram, Misc and DontCare -> ignored.
KITTI has no motorcycle, so that class is absent from the training labels.

Usage:
    python scripts/prepare_kitti_train.py \
        --labels runs/<user>/kitti/training/label_2 \
        --images runs/<user>/kitti/training/image_2 \
        --out runs/<user>/kitti_yolo
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_kitti import parse_label  # noqa: E402

NAMES = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}


def label_line(box: dict, width: int, height: int) -> str | None:
    x1, y1, x2, y2 = box["box"]
    x1 = max(0.0, min(float(width), x1))
    x2 = max(0.0, min(float(width), x2))
    y1 = max(0.0, min(float(height), y1))
    y2 = max(0.0, min(float(height), y2))
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    if w <= 0.0 or h <= 0.0:
        return None
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    return f"{box['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    os.link(src, dst)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a YOLO KITTI training set")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--buffer", type=int, default=30,
                        help="Frames dropped on each side of a split boundary")
    args = parser.parse_args(argv)

    labels = Path(args.labels)
    images = Path(args.images)
    out = Path(args.out)
    stems = sorted((p.stem for p in labels.glob("*.txt")), key=int)
    if not stems:
        raise SystemExit(f"no labels under {labels}")

    from PIL import Image

    first = images / f"{stems[0]}.png"
    if not first.exists():
        raise SystemExit(f"image not found: {first}")
    width, height = Image.open(first).size

    n = len(stems)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_idx = stems[:n_train]
    val_start = n_train + args.buffer
    val_idx = stems[val_start:val_start + n_val]
    test_start = val_start + n_val + args.buffer
    test_idx = stems[test_start:]
    if not test_idx:
        raise SystemExit("empty test split; lower --buffer")

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    per_class = {name: {} for name in splits}
    records = 0

    for split, subset in splits.items():
        image_dir = out / "images" / split
        label_dir = out / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        with (out / f"annotations_{split}.jsonl").open("w") as handle:
            for stem in subset:
                source_image = images / f"{stem}.png"
                if not source_image.exists():
                    continue
                link(source_image, image_dir / source_image.name)
                boxes, dontcare = parse_label(labels / f"{stem}.txt")
                lines = []
                for box in boxes:
                    line = label_line(box, width, height)
                    if line is None:
                        continue
                    lines.append(line)
                    table = per_class[split]
                    table[box["class_id"]] = table.get(box["class_id"], 0) + 1
                (label_dir / f"{stem}.txt").write_text("\n".join(lines))
                if split == "test":
                    handle.write(json.dumps({
                        "image": str(source_image),
                        "stem": stem,
                        "objects": boxes,
                        "dontcare": dontcare,
                    }) + "\n")
                    records += 1

    dataset = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": NAMES,
    }
    (out / "dataset.yaml").write_text(
        "path: {path}\ntrain: {train}\nval: {val}\nnames:\n".format(**dataset)
        + "".join(f"  {key}: {value}\n" for key, value in NAMES.items()))

    summary = {
        "images": n,
        "size": [width, height],
        "buffer_frames": args.buffer,
        "splits": {name: len(subset) for name, subset in splits.items()},
        "ranges": {
            "train": [int(train_idx[0]), int(train_idx[-1])],
            "val": [int(val_idx[0]), int(val_idx[-1])],
            "test": [int(test_idx[0]), int(test_idx[-1])],
        },
        "per_class": {name: {str(k): v for k, v in sorted(table.items())}
                      for name, table in per_class.items()},
        "test_annotations": records,
        "out": str(out),
    }
    (out / "split.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
