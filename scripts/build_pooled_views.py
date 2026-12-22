#!/usr/bin/env python
"""Build one training view whose split is drawn per **scenario**.

Why this exists
---------------
The datasets split per episode. Episodes are not scenarios: the collector
reuses spawn points, so the same (map, weather, start pose) appears in several
episodes. Measured on the two campaigns, exact reuse of the first saved pose is
rare and the "shared scenario" count depends entirely on the tolerance used:

* exact (map, x, y): 0 shared between v6 and v7; 242/267 distinct poses in v6,
  226/244 in v7, so reuse is mostly *within* a dataset;
* nearest-neighbour distance within 0.5 m: ~51 of v7's 244 poses, which is
  what chance looks like given the spawn-point density of these maps;
* a coarser key (weather dropped, or a 3 m bin) finds more, by construction.

So the key and its tolerance are a design decision, not a fact. This script
takes them explicitly (``--pose-tolerance``, ``--ignore-weather``), records
them in ``split.json``, and refuses to put two episodes on the same side of
the boundary by accident. An earlier version silently used 0.1 m rounding and
documented a "195 shared scenarios" figure that does not reproduce from the
telemetry; the docstring was corrected on 2026-11-10.

It assigns the split to the scenario and lets every episode inherit it.
Inputs are the existing `train-visible` views (filtered training labels,
physical validation labels) plus the datasets' telemetry, which carries the
start pose. The files are hard-linked, never copied, for the same reason as
`build_dataset_views.py`: a symlinked image directory lets ultralytics resolve
back to the source dataset and read the wrong labels.

Episode ids are not unique across datasets (v6 uses 25001+, v7 uses 1..244, but
nothing enforces that). The builder therefore namespaces episodes by dataset
before anything else and refuses to build if two datasets claim the same id,
because a collision would drop one dataset's episodes from the split and put
the other's scenario assignment in their place.

Usage:
    python scripts/build_pooled_views.py \
        --source runs/<user>/views/train-visible \
        --telemetry dataset_v6 \
        --source runs/<user>/views_v7/train-visible \
        --telemetry dataset_v7 \
        --out runs/<user>/views_pooled
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

EPISODE_RE = re.compile(r"ep(\d+)_f(\d+)")


def scenario_key(map_name: str, weather: str, x: float, y: float,
                 tolerance_m: float = 0.1,
                 ignore_weather: bool = False) -> tuple:
    """The unit of the split: one spawn point in one map (and weather).

    ``tolerance_m`` is the rounding grid of the pose. It is a design choice and
    is recorded in ``split.json``: 0.1 m is "exactly the same first saved
    frame", 1-3 m is "the same stretch of road". The two give very different
    counts and must not be mixed in one report.
    """
    if tolerance_m <= 0.0:
        raise ValueError("tolerance_m must be positive")
    grid = round(1.0 / tolerance_m)
    pose = (round(x * grid), round(y * grid))
    if ignore_weather:
        return (map_name,) + pose
    return (map_name, weather) + pose


def read_scenarios(dataset: Path, tolerance_m: float = 0.1,
                   ignore_weather: bool = False) -> dict[str, tuple]:
    """Namespaced episode id -> scenario key, from the first telemetry row.

    The id is prefixed with the dataset directory's name. Two campaigns can
    both have an ``ep001``; without the namespace the second one silently
    overwrites the first in the merge, and its images inherit a split drawn
    from the wrong scenario.
    """
    out: dict[str, tuple] = {}
    telemetry = dataset / "telemetry"
    for path in sorted(telemetry.glob("ego_ep*.csv")):
        digits = "".join(ch for ch in path.stem.split("ego_ep")[1] if ch.isdigit())
        if not digits:
            continue
        with path.open() as handle:
            row = next(csv.DictReader(handle), None)
        if row is None:
            continue
        out[f"{dataset.name}:{int(digits)}"] = scenario_key(
            row["map"], row["weather"], float(row["x"]), float(row["y"]),
            tolerance_m, ignore_weather)
    return out


def assign_splits(scenarios: list[tuple], val_fraction: float,
                  seed: int) -> dict[tuple, str]:
    """Scenario -> "train" or "val". Deterministic and disjoint."""
    unique = sorted(set(scenarios))
    random.Random(seed).shuffle(unique)
    n_val = max(1, int(round(len(unique) * val_fraction)))
    val = set(unique[:n_val])
    return {key: ("val" if key in val else "train") for key in unique}


def episode_of(filename: str) -> str | None:
    match = EPISODE_RE.search(filename)
    if not match:
        return None
    return str(int(match.group(1)))


def load_reuse_split(path: str | Path, tolerance_m: float,
                     ignore_weather: bool) -> dict[tuple, str]:
    """Scenario assignment from an earlier build, with a format check.

    ``split.json`` stores the scenario key as the same integer grid the builder
    uses, so it must be read back as such. Parsing it as metres silently moved
    every key by a factor of ``1/tolerance`` (12.3 m became 1230) and made a
    reused split look empty.
    """
    payload = json.loads(Path(path).read_text())
    missing = {"pose_tolerance_m", "ignore_weather", "scenario_split"} - set(payload)
    if missing:
        raise SystemExit(
            f"{path} was written by an older builder (no {sorted(missing)}); "
            "rebuild it before reusing the split")
    if abs(float(payload["pose_tolerance_m"]) - tolerance_m) > 1e-9:
        raise SystemExit(
            f"{path} uses tolerance {payload['pose_tolerance_m']} m, "
            f"this build asks for {tolerance_m} m")
    if bool(payload["ignore_weather"]) != bool(ignore_weather):
        raise SystemExit(
            f"{path} was built with ignore_weather={payload['ignore_weather']}; "
            "pass the same flag")
    width = 3 if ignore_weather else 4
    return {tuple(entry[:width]): entry[width]
            for entry in payload["scenario_split"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a view whose train/val split is per scenario")
    parser.add_argument("--source", action="append", required=True,
                        help="a train-visible view directory; repeat once per dataset")
    parser.add_argument("--telemetry", action="append", required=True,
                        help="the dataset directory holding telemetry/; same order as --source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-split", default=None,
                        help="split.json of an earlier build; reuse its scenario "
                             "assignment so several models can share one split")
    parser.add_argument("--pose-tolerance", type=float, default=0.1,
                        help="rounding grid of the start pose, metres. Recorded in "
                             "split.json; do not compare counts across tolerances.")
    parser.add_argument("--ignore-weather", action="store_true",
                        help="treat one spawn point in all weathers as one scenario")
    args = parser.parse_args(argv)

    if len(args.source) != len(args.telemetry):
        raise SystemExit("--source and --telemetry must be given in pairs")

    scenarios: dict[str, tuple] = {}
    for dataset in args.telemetry:
        dataset_path = Path(dataset)
        fresh = read_scenarios(dataset_path, args.pose_tolerance, args.ignore_weather)
        for episode, key in fresh.items():
            if episode in scenarios and scenarios[episode] != key:
                raise SystemExit(
                    f"episode id {episode} maps to two scenarios "
                    f"({scenarios[episode]} and {key}); dataset episode numbers "
                    "must be unique, or view the datasets separately")
            scenarios[episode] = key

    if args.reuse_split:
        split_of = load_reuse_split(args.reuse_split, args.pose_tolerance,
                                    args.ignore_weather)
        unknown = {key for key in scenarios.values() if key not in split_of}
        if unknown:
            raise SystemExit(
                f"{len(unknown)} scenarios are not in {args.reuse_split}; "
                "rebuild the source view with the same datasets, tolerance and "
                "weather setting")
    else:
        split_of = assign_splits(list(scenarios.values()), args.val_fraction, args.seed)

    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    missing_episode = 0
    for source, dataset in zip(args.source, args.telemetry):
        source = Path(source)
        namespace = Path(dataset).name
        for split in ("train", "val"):
            image_dir = source / "images" / split
            label_dir = source / "labels" / split
            for image in sorted(image_dir.glob("*.jpg")):
                episode = episode_of(image.name)
                if episode is None:
                    missing_episode += 1
                    continue
                episode = f"{namespace}:{episode}"
                if episode not in scenarios:
                    missing_episode += 1
                    continue
                target = split_of[scenarios[episode]]
                link = out / "images" / target / image.name
                if link.exists():
                    raise SystemExit(f"duplicate image name across sources: {image.name}")
                os.link(image, link)
                label = label_dir / (image.stem + ".txt")
                if label.exists():
                    os.link(label, out / "labels" / target / (image.stem + ".txt"))
                counts[target] += 1

    (out / "dataset.yaml").write_text(
        "path: {}\ntrain: images/train\nval: images/val\nnames:\n"
        "  0: pedestrian\n  1: cyclist\n  2: car\n  3: truck\n  4: motorcycle\n".format(out.resolve()))

    summary = {
        "sources": [str(Path(s).resolve()) for s in args.source],
        "datasets": [str(Path(d).resolve()) for d in args.telemetry],
        "pose_tolerance_m": args.pose_tolerance,
        "ignore_weather": bool(args.ignore_weather),
        "split_format": 2,
        "scenarios": len(split_of),
        "scenarios_val": sum(1 for v in split_of.values() if v == "val"),
        "images": counts,
        "missing_episode": missing_episode,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "scenario_split": [[*key, split] for key, split in sorted(split_of.items())],
    }
    (out / "split.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
