#!/usr/bin/env python
"""Build the CARLA + KITTI training mix.

The mix is the experiment "does a small real fraction repair the domain gap?".
Train is the CARLA training view plus every KITTI training image; val is the
KITTI validation block, so both arms are selected on the target domain. CARLA
validation is not used during training and is evaluated afterwards to check
that the synthetic performance did not collapse.

Images and labels are hard-linked, never symlinked: ultralytics resolves a
symlinked image back to its source and reads the wrong labels.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

NAMES = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}


def link(src: Path, dst: Path, prefix: str = "") -> None:
    target = dst / f"{prefix}{src.name}"
    if target.exists():
        return
    os.link(src, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mix CARLA views with KITTI")
    parser.add_argument("--carla", required=True,
                        help="CARLA view root with images/labels train and val")
    parser.add_argument("--kitti", required=True,
                        help="KITTI YOLO root from prepare_kitti_train.py")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    carla = Path(args.carla)
    kitti = Path(args.kitti)
    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"carla_train": 0, "kitti_train": 0, "kitti_val": 0}
    for src in sorted((carla / "images/train").iterdir()):
        link(src, out / "images/train")
        link(carla / "labels/train" / f"{src.stem}.txt", out / "labels/train")
        counts["carla_train"] += 1
    for src in sorted((kitti / "images/train").iterdir()):
        link(src, out / "images/train", prefix="kitti_")
        link(kitti / "labels/train" / f"{src.stem}.txt", out / "labels/train",
             prefix="kitti_")
        counts["kitti_train"] += 1
    for src in sorted((kitti / "images/val").iterdir()):
        link(src, out / "images/val", prefix="kitti_")
        link(kitti / "labels/val" / f"{src.stem}.txt", out / "labels/val",
             prefix="kitti_")
        counts["kitti_val"] += 1

    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {key}: {value}\n" for key, value in NAMES.items()))

    total = counts["carla_train"] + counts["kitti_train"]
    summary = {
        **counts,
        "train_images": total,
        "real_fraction": round(counts["kitti_train"] / total, 4) if total else 0.0,
        "out": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
