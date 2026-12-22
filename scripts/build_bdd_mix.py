#!/usr/bin/env python
"""Build the CARLA + BDD100K training mix.

The kitti_mix experiment added 10% real images and halved the missed real
crossings by day, but did not rescue night or rain. This mix asks the larger
question: with tens of thousands of real dash-cam frames, including rain, snow,
fog and night, does the detector reach the stock COCO model on real data while
keeping its CARLA performance?

Train is the CARLA training view plus the BDD100K training split minus a
held-out block; val is that held-out block, so selection happens on real data
without touching BDD val, which stays the test set (scripts/evaluate_bdd.py).
KITTI is left out so that it stays a clean held-out test as well.

BDD categories map to the project classes: person -> pedestrian, car -> car,
truck and bus -> truck. A CARLA cyclist or motorcycle box is the vehicle actor's,
rider included, while BDD boxes the rider and the bike separately, so each bike
or motor is merged with the rider that overlaps it most into one cyclist or
motorcycle box. Riderless bikes, riders without a bike, trains and traffic
signs/lights are dropped. (bdd_mix_pool_v8 was trained before this merge, with
rider -> cyclist and bikes dropped.)

Images and labels are hard-linked or written, never symlinked: ultralytics
resolves a symlinked image back to its source and reads the wrong labels.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import zipfile
from pathlib import Path

NAMES = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}
BDD_TO_PROJECT = {"person": 0, "pedestrian": 0, "car": 2, "truck": 3, "bus": 3}
TWO_WHEELERS = {"bike": 1, "bicycle": 1, "motor": 4, "motorcycle": 4}
WIDTH, HEIGHT = 1280, 720


def link(src: Path, target: Path) -> None:
    if not target.exists():
        os.link(src, target)


def overlap(a: dict, b: dict) -> float:
    return (max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
            * max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])))


def project_boxes(objects: list[dict]) -> list[tuple[int, dict]]:
    """(class id, box) pairs in the CARLA convention, riders merged into their bike."""
    boxes = [(BDD_TO_PROJECT[o["category"]], o["box2d"]) for o in objects
             if o.get("category") in BDD_TO_PROJECT and "box2d" in o]
    riders = [o["box2d"] for o in objects if o.get("category") == "rider" and "box2d" in o]
    for o in objects:
        if o.get("category") not in TWO_WHEELERS or "box2d" not in o or not riders:
            continue
        bike = o["box2d"]
        rider = max(riders, key=lambda r: overlap(r, bike))
        if overlap(rider, bike) == 0:
            continue
        riders.remove(rider)
        boxes.append((TWO_WHEELERS[o["category"]],
                      {"x1": min(bike["x1"], rider["x1"]), "y1": min(bike["y1"], rider["y1"]),
                       "x2": max(bike["x2"], rider["x2"]), "y2": max(bike["y2"], rider["y2"])}))
    return boxes


def yolo_lines(objects: list[dict]) -> list[str]:
    lines = []
    for class_id, box in project_boxes(objects):
        x1, y1 = max(0.0, box["x1"]), max(0.0, box["y1"])
        x2, y2 = min(float(WIDTH), box["x2"]), min(float(HEIGHT), box["y2"])
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{class_id} {(x1 + x2) / 2 / WIDTH:.6f} {(y1 + y2) / 2 / HEIGHT:.6f} "
                     f"{(x2 - x1) / WIDTH:.6f} {(y2 - y1) / HEIGHT:.6f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mix CARLA views with BDD100K")
    parser.add_argument("--carla", required=True, help="CARLA view root with images/labels train")
    parser.add_argument("--bdd", required=True, help="folder with bdd100k_labels.zip and bdd100k/images")
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-images", type=int, default=5000)
    parser.add_argument("--bdd-limit", type=int, default=None, help="max BDD train frames")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    carla, bdd, out = Path(args.carla), Path(args.bdd), Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"carla_train": 0, "bdd_train": 0, "bdd_val": 0, "bdd_missing_image": 0}
    for src in sorted((carla / "images/train").iterdir()):
        link(src, out / "images/train" / src.name)
        link(carla / "labels/train" / f"{src.stem}.txt", out / "labels/train" / f"{src.stem}.txt")
        counts["carla_train"] += 1

    image_dir = bdd / "bdd100k/images/100k/train"
    archive = zipfile.ZipFile(bdd / "bdd100k_labels.zip")
    names = sorted(n for n in archive.namelist() if "/train/" in n and n.endswith(".json"))
    random.Random(args.seed).shuffle(names)
    conditions: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    for position, name in enumerate(names):
        split = "val" if position < args.val_images else "train"
        if split == "train" and args.bdd_limit is not None and counts["bdd_train"] >= args.bdd_limit:
            break
        item = json.loads(archive.read(name))
        image = image_dir / f"{Path(name).stem}.jpg"
        if not image.exists():
            counts["bdd_missing_image"] += 1
            continue
        objects = (item.get("frames") or [{}])[0].get("objects") or item.get("labels") or []
        stem = f"bdd_{image.stem}"
        link(image, out / "images" / split / f"{stem}.jpg")
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_lines(objects)))
        counts[f"bdd_{split}"] += 1
        attributes = item.get("attributes") or {}
        key = f"{attributes.get('timeofday', '?')}/{attributes.get('weather', '?')}"
        conditions[split][key] = conditions[split].get(key, 0) + 1

    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {key}: {value}\n" for key, value in NAMES.items()))
    total = counts["carla_train"] + counts["bdd_train"]
    summary = {**counts, "train_images": total,
               "real_fraction": round(counts["bdd_train"] / total, 4) if total else 0.0,
               "conditions": conditions, "out": str(out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
