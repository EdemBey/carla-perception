"""Train/validation leakage checks for the CARLA dataset.

The split is made per episode, so frames from one drive never appear in both
splits. This script verifies that claim instead of trusting it, and reports the
weaker forms of overlap that an episode split does not remove:

  * the same map and weather in both splits;
  * the same ego spawn point in both splits;
  * empty frames, which inflate validation accuracy if they are unevenly spread;
  * files without a matching label or image;
  * manifest counters that no longer match the files on disk.

Hard failures (exit code 1) are only the ones that break the split itself:
an episode or a frame present in both splits, or a manifest split that
contradicts the file names.

Usage:
    python scripts/check_leakage.py --dataset dataset_v4
    python scripts/check_leakage.py --dataset dataset_v4 --out runs/leakage
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.paths import run_dir  # noqa: E402

STEM_RE = re.compile(r"^ep(\d+)_f(\d+)$")
CLASS_NAMES = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}


def parse_stem(stem: str) -> tuple[int, int] | None:
    match = STEM_RE.match(stem)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def list_stems(directory: Path, suffix: str) -> dict[str, tuple[int, int]]:
    """Maps each file stem in a directory to (episode, frame)."""
    result: dict[str, tuple[int, int]] = {}
    if not directory.is_dir():
        return result
    for path in directory.iterdir():
        if not path.is_file() or not path.name.endswith(suffix):
            continue
        stem = path.name[: -len(suffix)]
        parsed = parse_stem(stem)
        if parsed is not None:
            result[stem] = parsed
    return result


def split_summary(dataset: Path, split: str) -> dict:
    images = list_stems(dataset / "images" / split, ".jpg")
    labels = list_stems(dataset / "labels" / split, ".txt")

    episodes = defaultdict(int)
    for episode, _ in images.values():
        episodes[episode] += 1

    missing_labels = sorted(set(images) - set(labels))
    missing_images = sorted(set(labels) - set(images))

    empty = 0
    class_counts = defaultdict(int)
    for stem in labels:
        path = dataset / "labels" / split / f"{stem}.txt"
        try:
            lines = [line for line in path.read_text().splitlines() if line.strip()]
        except OSError:
            continue
        if not lines:
            empty += 1
        for line in lines:
            try:
                class_counts[int(line.split()[0])] += 1
            except (ValueError, IndexError):
                continue

    return {
        "split": split,
        "images": len(images),
        "labels": len(labels),
        "episodes": {str(key): value for key, value in sorted(episodes.items())},
        "episode_set": set(episodes),
        "stems": set(images),
        "missing_labels": missing_labels,
        "missing_images": missing_images,
        "empty_labels": empty,
        "class_counts": {
            CLASS_NAMES.get(key, str(key)): value
            for key, value in sorted(class_counts.items())
        },
    }


def telemetry_overlap(dataset: Path, train_episodes: set[int],
                      val_episodes: set[int]) -> dict:
    """Compares map, weather and ego spawn point between the two splits."""
    telemetry = dataset / "telemetry"

    def episode_context(episodes: set[int]) -> dict:
        maps = set()
        weathers = set()
        pairs = set()
        spawns = set()
        for episode in episodes:
            path = telemetry / f"ego_ep{episode:03d}.csv"
            if not path.exists():
                continue
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                first = next(reader, None)
            if first is None:
                continue
            map_name = first.get("map", "")
            weather = first.get("weather", "")
            maps.add(map_name)
            weathers.add(weather)
            pairs.add((map_name, weather))
            try:
                spawns.add((round(float(first["x"])), round(float(first["y"]))))
            except (KeyError, ValueError):
                continue
        return {
            "maps": maps,
            "weathers": weathers,
            "pairs": pairs,
            "spawns": spawns,
        }

    train = episode_context(train_episodes)
    val = episode_context(val_episodes)
    shared_spawns = train["spawns"] & val["spawns"]
    return {
        "train_maps": sorted(train["maps"]),
        "val_maps": sorted(val["maps"]),
        "shared_maps": sorted(train["maps"] & val["maps"]),
        "train_weathers": sorted(train["weathers"]),
        "val_weathers": sorted(val["weathers"]),
        "shared_weathers": sorted(train["weathers"] & val["weathers"]),
        "shared_map_weather_pairs": sorted(f"{m}/{w}" for m, w in train["pairs"] & val["pairs"]),
        "train_spawn_points": len(train["spawns"]),
        "val_spawn_points": len(val["spawns"]),
        "shared_spawn_points": len(shared_spawns),
        "shared_spawn_fraction_of_val": (
            round(len(shared_spawns) / len(val["spawns"]), 3) if val["spawns"] else None
        ),
    }


def check(dataset: Path) -> dict:
    train = split_summary(dataset, "train")
    val = split_summary(dataset, "val")

    hard: list[str] = []
    warnings: list[str] = []

    episode_overlap = sorted(train["episode_set"] & val["episode_set"])
    if episode_overlap:
        hard.append(
            "episodes in both splits: "
            + ", ".join(str(episode) for episode in episode_overlap[:20])
        )

    stem_overlap = sorted(train["stems"] & val["stems"])
    if stem_overlap:
        hard.append(f"{len(stem_overlap)} identical frame stems in both splits")

    if train["missing_labels"]:
        warnings.append(f"{len(train['missing_labels'])} train images without a label")
    if val["missing_labels"]:
        warnings.append(f"{len(val['missing_labels'])} val images without a label")
    if train["missing_images"]:
        warnings.append(f"{len(train['missing_images'])} train labels without an image")
    if val["missing_images"]:
        warnings.append(f"{len(val['missing_images'])} val labels without an image")

    manifest_path = dataset / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            warnings.append("manifest.json is not valid JSON")
    else:
        warnings.append("manifest.json is missing")

    manifest_disagreements = []
    for episode, record in manifest.get("episodes", {}).items():
        try:
            episode_id = int(episode)
        except ValueError:
            continue
        recorded = record.get("split")
        if episode_id in train["episode_set"] and recorded != "train":
            manifest_disagreements.append(f"{episode}: manifest={recorded}, files=train")
        if episode_id in val["episode_set"] and recorded != "val":
            manifest_disagreements.append(f"{episode}: manifest={recorded}, files=val")
    if manifest_disagreements:
        hard.append(
            "manifest split contradicts file names: "
            + "; ".join(manifest_disagreements[:10])
        )

    actual_total = train["images"] + val["images"]
    if manifest.get("frames") not in (None, actual_total):
        warnings.append(
            f"manifest frames={manifest.get('frames')} but files={actual_total} "
            "(expected while collection is running, or after a merged chunk)"
        )

    telemetry = telemetry_overlap(dataset, train["episode_set"], val["episode_set"])

    if telemetry["shared_spawn_points"]:
        warnings.append(
            f"{telemetry['shared_spawn_points']} ego spawn points appear in both splits "
            f"({telemetry['shared_spawn_fraction_of_val']} of val spawn points)"
        )
    if train["empty_labels"] and val["empty_labels"]:
        train_share = round(train["empty_labels"] / max(train["labels"], 1), 3)
        val_share = round(val["empty_labels"] / max(val["labels"], 1), 3)
        warnings.append(
            f"empty frames: train {train_share}, val {val_share}"
        )

    return {
        "dataset": str(dataset),
        "hard_failures": hard,
        "warnings": warnings,
        "train": {key: value for key, value in train.items()
                  if key not in ("episode_set", "stems")},
        "val": {key: value for key, value in val.items()
                if key not in ("episode_set", "stems")},
        "telemetry": telemetry,
        "manifest": {
            "frames": manifest.get("frames"),
            "train": manifest.get("train"),
            "val": manifest.get("val"),
            "episodes": len(manifest.get("episodes", {})),
        },
    }


def markdown(report: dict) -> str:
    train = report["train"]
    val = report["val"]
    telemetry = report["telemetry"]
    status = "FAIL" if report["hard_failures"] else "PASS"
    lines = [
        f"# Data leakage check: {status}",
        "",
        f"Dataset: `{report['dataset']}`",
        "",
        "## Split",
        "",
        "| Split | Frames | Episodes | Empty frames |",
        "|---|---|---|---|",
        f"| train | {train['images']} | {len(train['episodes'])} | {train['empty_labels']} |",
        f"| val | {val['images']} | {len(val['episodes'])} | {val['empty_labels']} |",
        "",
        "## Hard checks",
        "",
    ]
    if report["hard_failures"]:
        lines += [f"- FAIL: {item}" for item in report["hard_failures"]]
    else:
        lines.append("- No episode or frame appears in both splits.")
        lines.append("- The manifest agrees with the file names.")
    lines += [
        "",
        "## Soft checks",
        "",
    ]
    if report["warnings"]:
        lines += [f"- WARN: {item}" for item in report["warnings"]]
    else:
        lines.append("- None.")
    lines += [
        "",
        "## Shared domain",
        "",
        f"- Shared maps: {', '.join(telemetry['shared_maps']) or 'none'}",
        f"- Shared weather presets: {', '.join(telemetry['shared_weathers']) or 'none'}",
        f"- Shared map/weather pairs: {len(telemetry['shared_map_weather_pairs'])}",
        f"- Shared ego spawn points: {telemetry['shared_spawn_points']} "
        f"({telemetry['shared_spawn_fraction_of_val']} of val)",
        "",
        "Shared maps, weather and spawn points are not leakage of the same drive,",
        "but they do mean the validation set is not a new environment. The report",
        "should say so and should not claim cross-city generalisation.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the dataset split for leakage")
    parser.add_argument("--dataset", default="dataset_v4")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dataset = Path(args.dataset)
    report = check(dataset)

    out_dir = Path(args.out) if args.out else run_dir("leakage")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leakage.json").write_text(json.dumps(report, indent=2))
    (out_dir / "leakage.md").write_text(markdown(report))

    print(markdown(report))
    print(f"output: {out_dir}")
    return 1 if report["hard_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
