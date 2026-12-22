#!/usr/bin/env python
"""rebuild_manifest.py - reconstruct manifest.json and dataset.yaml from files.

Why this exists
---------------
A chunked collection writes the manifest at the end of each chunk and merges it
with the previous one. If a chunk is re-run, or a dataset is assembled by hand,
the counters can drift or disappear. The files on disk are the truth; the
manifest is a cache.

This tool reads the dataset directory and derives the counters from the files.
It is read-only with respect to images and labels: the only thing it writes is
manifest.json and dataset.yaml.

Usage:
    .venv/bin/python scripts/rebuild_manifest.py --dataset <path>
    .venv/bin/python scripts/rebuild_manifest.py --dataset <path> --force
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.dataset_writer import CLASS_NAMES  # noqa: E402

STEM_SPLITS = ("train", "val")


def episode_of(stem: str) -> int | None:
    if not stem.startswith("ep"):
        return None
    try:
        return int(stem[2:].split("_", 1)[0])
    except ValueError:
        return None


def scan(dataset: Path) -> dict:
    """Derives every counter from the files on disk."""
    frames_per_split: dict[str, int] = {}
    empty_per_split: dict[str, int] = {}
    episodes: dict[str, dict] = {}
    class_counts: dict[str, int] = defaultdict(int)
    total_frames = 0
    total_empty = 0

    for split in STEM_SPLITS:
        images = sorted((dataset / "images" / split).glob("*.jpg"))
        labels = (dataset / "labels" / split)
        frames_per_split[split] = len(images)
        empty = 0
        total_frames += len(images)

        for image in images:
            episode = episode_of(image.stem)
            if episode is None:
                continue
            entry = episodes.setdefault(str(episode), {
                "split": split,
                "frames": 0,
                "objects": 0,
            })
            entry["frames"] += 1

            label = labels / f"{image.stem}.txt"
            if not label.exists():
                continue
            lines = [line for line in label.read_text().splitlines() if line.strip()]
            if not lines:
                empty += 1
                continue
            entry["objects"] += len(lines)
            for line in lines:
                try:
                    class_id = int(line.split()[0])
                except (ValueError, IndexError):
                    continue
                class_counts[CLASS_NAMES.get(class_id, str(class_id))] += 1

        empty_per_split[split] = empty
        total_empty += empty

    return {
        "frames": total_frames,
        "train": frames_per_split.get("train", 0),
        "val": frames_per_split.get("val", 0),
        "empty": total_empty,
        "empty_train": empty_per_split.get("train", 0),
        "empty_val": empty_per_split.get("val", 0),
        "split": "episode",
        "class_counts": dict(class_counts),
        "episodes": episodes,
    }


def write_dataset_yaml(dataset: Path) -> Path:
    names = "\n".join(f"  {index}: {name}" for index, name in CLASS_NAMES.items())
    path = dataset / "dataset.yaml"
    path.write_text(
        f"path: {dataset.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n{names}\n"
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild manifest.json and dataset.yaml from the files on disk")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing manifest.json")
    args = parser.parse_args(argv)

    dataset = Path(args.dataset).resolve()
    if not (dataset / "images").is_dir():
        raise SystemExit(f"no images directory under {dataset}")

    manifest_path = dataset / "manifest.json"
    if manifest_path.exists() and not args.force:
        raise SystemExit(
            f"{manifest_path} already exists; pass --force to overwrite it")
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            previous = {}
    else:
        previous = {}

    counters = scan(dataset)
    counters["seed"] = previous.get("seed", 42)
    counters["train_val_split"] = previous.get("train_val_split", 0.8)
    counters["chunks"] = previous.get("chunks", 0)

    manifest_path.write_text(json.dumps(counters, indent=2))
    yaml_path = write_dataset_yaml(dataset)

    print(f"dataset:  {dataset}")
    print(f"frames:   {counters['frames']} "
          f"(train {counters['train']}, val {counters['val']})")
    print(f"empty:    {counters['empty']} "
          f"(train {counters['empty_train']}, val {counters['empty_val']})")
    print(f"episodes: {len(counters['episodes'])}")
    print("classes:")
    for name in CLASS_NAMES.values():
        print(f"  {name:<12} {counters['class_counts'].get(name, 0)}")
    print(f"manifest: {manifest_path}")
    print(f"yaml:     {yaml_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
