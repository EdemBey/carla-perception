#!/usr/bin/env python
"""Evaluate one detector per weather on frames it never trained on.

The pooled checkpoint was trained on ``views_pool_v7``, whose split is not the
same as v7's own split: 7,481 of v7's 8,538 validation frames are in its
training set, so scoring on ``data/datasets/v7/images/val`` reports a leaked
number. This script takes the checkpoint's own held-out directory
(``views_pool_v7/images/val``), groups those frames by the weather of their
episode, and runs ultralytics val on each group.

    .venv/bin/python scripts/eval_by_weather.py \
        --model runs/stud-edem/train/pool_v7_yolo26s_s0/weights/best.pt \
        --heldout runs/stud-edem/views_pool_v7/images/val \
        --out runs/stud-edem/eval/by_weather_pool_v7
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

NAMES = ["pedestrian", "cyclist", "car", "truck", "motorcycle"]
WEATHER_ORDER = ["ClearNoon", "ClearSunset", "CloudyNight", "ClearNight",
                 "WetSunset", "HardRain", "DenseFog"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--heldout", required=True,
                        help="directory of frames the checkpoint did not train on")
    parser.add_argument("--telemetry", default="data/datasets/v7/telemetry",
                        help="episode telemetry that maps an episode to a weather")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def episode_of(stem: str) -> int | None:
    try:
        return int(stem.split("_")[0][2:])
    except (ValueError, IndexError):
        return None


def weather_by_episode(telemetry: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for path in sorted(telemetry.glob("ego_ep*.csv")):
        try:
            with path.open() as handle:
                row = next(csv.DictReader(handle))
        except (StopIteration, OSError):
            continue
        mapping[int(row["episode"])] = row["weather"]
    return mapping


def main() -> int:
    args = parse_args()
    heldout = Path(args.heldout)
    frames = sorted(path for path in heldout.iterdir() if path.suffix == ".jpg")
    if not frames:
        print(f"no frames in {heldout}")
        return 1

    mapping = weather_by_episode(Path(args.telemetry))
    grouped: dict[str, list[Path]] = defaultdict(list)
    for frame in frames:
        episode = episode_of(frame.stem)
        if episode is None or episode not in mapping:
            continue
        grouped[mapping[episode]].append(frame)

    out = Path(args.out)
    lists = out / "lists"
    lists.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    summary: dict[str, dict] = {}
    for weather in WEATHER_ORDER:
        group = grouped.get(weather, [])
        if not group:
            print(f"skip {weather}: no held-out frames")
            continue
        listing = lists / f"{weather}.txt"
        listing.write_text("\n".join(str(path.resolve()) for path in group) + "\n")
        config = lists / f"{weather}.yaml"
        config.write_text(
            f"path: {Path(group[0]).parent.parent.parent.resolve()}\n"
            f"train: {listing.resolve()}\nval: {listing.resolve()}\nnames:\n"
            + "".join(f"  {index}: {name}\n" for index, name in enumerate(NAMES)))

        result = model.val(data=str(config), split="val", imgsz=args.imgsz,
                           device=args.device, verbose=False, plots=False,
                           project=str(out), name=weather, exist_ok=True)
        summary[weather] = {
            "frames": len(group),
            "mAP50": round(float(result.box.map50), 4),
            "mAP50-95": round(float(result.box.map), 4),
            "precision": round(float(result.box.mp), 4),
            "recall": round(float(result.box.mr), 4),
        }
        print(weather, summary[weather], flush=True)

    (out / "by_weather.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out / 'by_weather.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
