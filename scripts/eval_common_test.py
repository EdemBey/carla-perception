#!/usr/bin/env python
"""eval_common_test.py - score several detectors on one held-out test collection.

Every image of the collection (both of its splits) is scored against the
physical labels, overall and per weather preset, so detectors trained on
different label versions meet one ground truth that none of them has seen.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CLASS_NAMES = ["pedestrian", "cyclist", "car", "truck", "motorcycle"]


def weather_of_episodes(dataset: Path) -> dict[int, str]:
    weather = {}
    for path in (dataset / "telemetry").glob("meta_ep*.json"):
        meta = json.loads(path.read_text())
        weather[int(meta["episode"])] = str(meta["weather"])
    return weather


def write_lists(dataset: Path, out: Path) -> dict[str, Path]:
    """One image list per weather plus 'all'; returns a dataset yaml per list."""
    out = out.resolve()
    weather = weather_of_episodes(dataset)
    groups: dict[str, list[str]] = defaultdict(list)
    for split in ("train", "val"):
        for image in sorted((dataset / "images" / split).glob("*.jpg")):
            episode = int(image.stem.split("_")[0][2:])
            groups["all"].append(str(image.resolve()))
            groups[weather.get(episode, "unknown")].append(str(image.resolve()))
    yamls = {}
    for name, images in groups.items():
        listing = out / f"{name}.txt"
        listing.write_text("\n".join(images) + "\n")
        yaml = out / f"{name}.yaml"
        names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
        yaml.write_text(f"path: {out}\ntrain: {listing}\nval: {listing}\nnames:\n{names}\n")
        yamls[name] = yaml
    return yamls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", action="append", required=True, help="name=path")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    yamls = write_lists(Path(args.dataset), out)
    results: dict = {"images": {n: len((out / f"{n}.txt").read_text().split()) for n in yamls}}
    for spec in args.model:
        name, weights = spec.split("=", 1)
        results[name] = {}
        for group, yaml in sorted(yamls.items()):
            r = YOLO(weights).val(data=str(yaml), imgsz=args.imgsz, verbose=False,
                                  plots=False, project=str(out / "val"), name=f"{name}_{group}")
            per_class = {CLASS_NAMES[int(c)]: round(float(ap), 4)
                         for c, ap in zip(r.box.ap_class_index, r.box.ap50)}
            results[name][group] = {
                "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
                "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
                "per_class_AP50": per_class,
            }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
