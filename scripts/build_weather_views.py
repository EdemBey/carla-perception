#!/usr/bin/env python
"""Build per-weather views over the shared datasets.

The canonical datasets stay where they are. A view is a directory under
``data/datasets/by_weather/<Weather>/`` that holds

* ``samples/``      - symlinks to a few representative frames (RGB + depth),
* ``road_v7_*.txt`` - frame lists for the road-user detector, one per split,
* ``road.yaml``     - a YOLO config that trains on those lists,
* ``signs_*.txt`` / ``signs.yaml`` - the same for the sign/light detector,
* ``README.md``     - counts, maps and how to use the view,
* ``road/``, ``signs/`` - full dataset trees (images, labels, depth, lidar,
  visualizations, telemetry) of relative symlinks, with a ``dataset.yaml``,
* ``STATS.md`` / ``stats.json`` - data statistics of the weather.

``by_weather/COMPARE.md`` puts all weathers side by side.

Nothing is copied: the lists are paths and everything else is a symlink, so a
view costs a few megabytes of directory entries.

Usage:
    .venv/bin/python scripts/build_weather_views.py
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/srv/carla/carla-project")
DATA = ROOT / "data"
ROAD = DATA / "datasets/v7"
SIGNS = DATA / "runs/stud-edem/signs_clean"
OUT = DATA / "datasets/by_weather"

ROAD_NAMES = ["pedestrian", "cyclist", "car", "truck", "motorcycle"]
SIGN_NAMES = ["traffic_sign", "traffic_light"]
WEATHERS = ["ClearNoon", "ClearSunset", "CloudyNight", "ClearNight",
            "WetSunset", "HardRain", "DenseFog"]


def read_telemetry(dataset: Path) -> dict[int, dict]:
    """episode -> {weather, map}, taken from the first row of its telemetry."""
    episodes: dict[int, dict] = {}
    for path in sorted((dataset / "telemetry").glob("ego_ep*.csv")):
        try:
            with path.open() as handle:
                row = next(csv.DictReader(handle))
        except (StopIteration, OSError):
            continue
        episodes[int(row["episode"])] = {"weather": row["weather"],
                                         "map": row["map"]}
    return episodes


def split_frames(dataset: Path) -> dict[str, list[Path]]:
    frames: dict[str, list[Path]] = {"train": [], "val": []}
    for split in frames:
        directory = dataset / "images" / split
        if directory.is_dir():
            frames[split] = sorted(directory.glob("*.jpg"))
    return frames


def episode_of(stem: str) -> int | None:
    try:
        return int(stem.split("_")[0][2:])
    except (ValueError, IndexError):
        return None


def label_counts(dataset: Path, split: str, stem: str) -> Counter:
    path = dataset / "labels" / split / f"{stem}.txt"
    counts: Counter = Counter()
    if not path.exists():
        return counts
    for line in path.read_text().splitlines():
        if line.strip():
            counts[int(line.split()[0])] += 1
    return counts


def pick_samples(dataset: Path, frames: dict[str, list[Path]],
                 episodes: dict[int, dict], weather: str, per_map: int = 1,
                 minimum: int = 3,
                 allowed: set[str] | None = None) -> list[tuple[Path, str, str]]:
    """One frame per map with at least `minimum` objects, deterministic.

    ``allowed`` restricts the choice to given stems. The sign collection keeps
    its sign boxes in ``signs/meta.jsonl`` and its YOLO labels are road users,
    so label counts cannot be used to find a frame that shows a sign.
    """
    by_map: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    for split, paths in frames.items():
        for path in paths:
            if allowed is not None and path.stem not in allowed:
                continue
            episode = episode_of(path.stem)
            if episode is None or episode not in episodes:
                continue
            if episodes[episode]["weather"] != weather:
                continue
            by_map[episodes[episode]["map"]].append((path, split))
    picked: list[tuple[Path, str, str]] = []
    for map_name in sorted(by_map):
        candidates = sorted(by_map[map_name], key=lambda item: item[0].name)
        chosen: list[tuple[Path, str]] = []
        for path, split in candidates:
            if len(chosen) >= per_map:
                break
            if allowed is not None:
                chosen.append((path, split))
                continue
            if sum(label_counts(dataset, split, path.stem).values()) >= minimum:
                chosen.append((path, split))
        for path, split in chosen:
            picked.append((path, split, map_name))
    return picked


def stems_with_signs(dataset: Path) -> set[str]:
    """Frames whose metadata actually lists a sign or a light."""
    stems: set[str] = set()
    path = dataset / "signs" / "meta.jsonl"
    if not path.exists():
        return stems
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("signs") or row.get("lights"):
            stems.add(row["stem"])
    return stems


def write_list(path: Path, dataset: Path, rows: list[tuple[Path, str]]) -> int:
    """Absolute paths: ultralytics uses list entries as given, not against
    ``path:``, so a relative entry would resolve against the caller's cwd."""
    lines = [str(frame.resolve()) for frame, _ in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def yaml_for(dataset: Path, view: Path, names: list[str], stem: str) -> str:
    lines = [
        f"path: {dataset}",
        f"train: {view / (stem + '_train.txt')}",
        f"val: {view / (stem + '_val.txt')}",
        "names:",
    ]
    lines += [f"  {index}: {name}" for index, name in enumerate(names)]
    return "\n".join(lines) + "\n"


def symlink(source: Path, target: Path) -> None:
    if target.is_symlink() or target.exists():
        target.unlink()
    os.symlink(os.path.relpath(source, target.parent), target)


# --------------------------------------------------------------------------
# Full per-weather trees of symlinks
#
# ``<Weather>/road/`` and ``<Weather>/signs/`` mirror the dataset layout
# (images, labels, depth, lidar, visualizations, telemetry), one relative
# symlink per file. The directories themselves are real, so ultralytics finds
# the labels next to the images and never resolves back to the source tree.
# This matters for the sign collection: its own ``labels/`` hold road users,
# and the sign boxes live in ``signs/labels/``.
# --------------------------------------------------------------------------

# Per-weather evaluation on the checkpoint's own held-out split. The v7
# validation split is not used: most of it is in pool_v7's training set.
EVAL_HELDOUT = DATA / "runs/stud-edem/eval/by_weather_pool_v7/by_weather.json"
STOPPED_MPS = 0.1
BANDS = ((0.0, 12.0, "0-12m"), (12.0, 25.0, "12-25m"), (25.0, float("inf"), "25m+"))


def frame_of(stem: str) -> int | None:
    try:
        return int(stem.split("_f")[1])
    except (ValueError, IndexError):
        return None


def build_farm(dataset: Path, farm: Path, rows: dict[str, list[Path]],
               episodes: set[int], sign_labels: bool) -> dict:
    """Mirror the frames in ``rows`` under ``farm``; return per-modality counts."""
    if farm.exists():
        shutil.rmtree(farm)  # only symlinks and generated files live here
    linked: Counter = Counter()
    missing: Counter = Counter()

    def link(source: Path, target: Path, key: str) -> None:
        if source.exists():
            os.symlink(os.path.relpath(source, target.parent), target)
            linked[key] += 1
        else:
            missing[key] += 1

    for split, paths in rows.items():
        dirs = {name: farm / name / split for name in
                ("images", "labels", "depth", "lidar", "visualizations")}
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        for image in paths:
            stem = image.stem
            link(image, dirs["images"] / image.name, "images")
            label = (dataset / "signs" / "labels" / f"{stem}.txt" if sign_labels
                     else dataset / "labels" / split / f"{stem}.txt")
            link(label, dirs["labels"] / f"{stem}.txt", "labels")
            link(dataset / "depth" / split / f"{stem}.npy",
                 dirs["depth"] / f"{stem}.npy", "depth")
            link(dataset / "depth" / split / f"{stem}_vis.png",
                 dirs["depth"] / f"{stem}_vis.png", "depth_vis")
            link(dataset / "lidar" / split / f"{stem}.bin",
                 dirs["lidar"] / f"{stem}.bin", "lidar")
            link(dataset / "visualizations" / split / image.name,
                 dirs["visualizations"] / image.name, "visualizations")

    telemetry = farm / "telemetry"
    telemetry.mkdir(parents=True, exist_ok=True)
    for episode in sorted(episodes):
        for source in sorted((dataset / "telemetry").glob(f"*_ep{episode:03d}.*")):
            link(source, telemetry / source.name, "telemetry")
    if sign_labels:
        link(dataset / "signs" / "meta.jsonl", farm / "meta.jsonl", "meta")
    return {"linked": dict(linked), "missing": dict(missing)}


def farm_yaml(farm: Path, names: list[str], has_val: bool) -> str:
    lines = [f"path: {farm}", "train: images/train"]
    if has_val:
        lines.append("val: images/val")
    else:
        lines += ["# No validation episodes in this weather: val falls back to the",
                  "# training frames, so a val run here measures seen data.",
                  "val: images/train"]
    lines.append("names:")
    lines += [f"  {index}: {name}" for index, name in enumerate(names)]
    return "\n".join(lines) + "\n"


def read_labels(dataset: Path, rows: dict[str, list[Path]],
                sign_labels: bool) -> tuple[Counter, int, int]:
    """Class counts, frames without any box, frames read."""
    classes: Counter = Counter()
    empty = 0
    total = 0
    for split, paths in rows.items():
        for image in paths:
            path = (dataset / "signs" / "labels" / f"{image.stem}.txt" if sign_labels
                    else dataset / "labels" / split / f"{image.stem}.txt")
            total += 1
            count = 0
            if path.exists():
                for line in path.read_text().splitlines():
                    if line.strip():
                        classes[int(line.split()[0])] += 1
                        count += 1
            if count == 0:
                empty += 1
    return classes, empty, total


def read_motion(dataset: Path, saved: set[tuple[int, int]],
                episodes: set[int]) -> dict:
    """Ego speed over the saved frames, from ``ego_epNNN.csv``."""
    speeds: list[float] = []
    friction: set[str] = set()
    for episode in sorted(episodes):
        path = dataset / "telemetry" / f"ego_ep{episode:03d}.csv"
        if not path.exists():
            continue
        with path.open() as handle:
            for row in csv.DictReader(handle):
                try:
                    key = (int(row["episode"]), int(row["frame_id"]))
                except (KeyError, ValueError):
                    continue
                if key in saved:
                    speeds.append(float(row["speed_mps"]))
                    friction.add(row.get("friction", ""))
    if not speeds:
        return {}
    return {
        "frames_with_telemetry": len(speeds),
        "speed_mean_mps": round(sum(speeds) / len(speeds), 2),
        "stopped_share": round(sum(s < STOPPED_MPS for s in speeds) / len(speeds), 4),
        "friction": sorted(f for f in friction if f),
    }


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def read_objects(dataset: Path, saved: set[tuple[int, int]],
                 episodes: set[int]) -> dict:
    """Distance and box size of the annotated objects, from ``objects_epNNN.csv``."""
    distances: dict[int, list[float]] = defaultdict(list)
    areas: list[float] = []
    for episode in sorted(episodes):
        path = dataset / "telemetry" / f"objects_ep{episode:03d}.csv"
        if not path.exists():
            continue
        with path.open() as handle:
            for row in csv.DictReader(handle):
                try:
                    key = (int(row["episode"]), int(row["frame_id"]))
                    distance = float(row["distance_m"])
                    klass = int(row["class_id"])
                except (KeyError, ValueError):
                    continue
                if key not in saved:
                    continue
                distances[klass].append(distance)
                try:
                    areas.append(float(row["bbox_area"]))
                except (KeyError, ValueError):
                    pass
    every = [d for values in distances.values() for d in values]
    if not every:
        return {}

    def bands(values: list[float]) -> dict:
        return {name: round(sum(low <= v < high for v in values) / len(values), 4)
                for low, high, name in BANDS}

    pedestrians = distances.get(0, [])
    return {
        "objects": len(every),
        "distance_median_m": round(median(every), 2),
        "distance_bands": bands(every),
        "pedestrian_distance_median_m": (round(median(pedestrians), 2)
                                         if pedestrians else None),
        "pedestrian_distance_bands": bands(pedestrians) if pedestrians else {},
        "bbox_area_median_px": round(median(areas), 1) if areas else None,
    }


def read_eval(path: Path) -> dict[str, dict]:
    """Per-weather pool_v7 metrics on its held-out split."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {weather: {"heldout_frames": row["frames"], "mAP50": row["mAP50"],
                      "mAP50_95": row["mAP50-95"], "recall": row["recall"]}
            for weather, row in raw.items()}


def share(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def weather_stats(weather: str, road_rows, road_eps, road_maps, road_farm,
                  sign_rows, sign_eps, sign_maps, sign_farm, evaluation) -> dict:
    road_saved = {(episode_of(p.stem), frame_of(p.stem))
                  for rows in road_rows.values() for p in rows}
    classes, empty, total = read_labels(ROAD, road_rows, sign_labels=False)
    boxes = sum(classes.values())
    stats = {
        "weather": weather,
        "road": {
            "frames": {split: len(rows) for split, rows in road_rows.items()},
            "episodes": len(road_eps),
            "maps": dict(road_maps.most_common()),
            "boxes": boxes,
            "boxes_per_frame": round(boxes / total, 2) if total else 0.0,
            "empty_frame_share": share(empty, total),
            "classes": {ROAD_NAMES[k]: classes.get(k, 0) for k in range(len(ROAD_NAMES))},
            "class_share": {ROAD_NAMES[k]: share(classes.get(k, 0), boxes)
                            for k in range(len(ROAD_NAMES))},
            "motion": read_motion(ROAD, road_saved, road_eps),
            "telemetry_objects": read_objects(ROAD, road_saved, road_eps),
            "links": road_farm,
            "detector_pool_v7": evaluation.get(weather),
        },
    }
    if sign_eps:
        sign_classes, sign_empty, sign_total = read_labels(SIGNS, sign_rows,
                                                           sign_labels=True)
        stats["signs"] = {
            "frames": {split: len(rows) for split, rows in sign_rows.items()},
            "episodes": len(sign_eps),
            "maps": dict(sign_maps.most_common()),
            "classes": {SIGN_NAMES[k]: sign_classes.get(k, 0)
                        for k in range(len(SIGN_NAMES))},
            "per_frame": {SIGN_NAMES[k]: round(sign_classes.get(k, 0) / sign_total, 2)
                          for k in range(len(SIGN_NAMES))} if sign_total else {},
            "empty_frame_share": share(sign_empty, sign_total),
            "links": sign_farm,
        }
    else:
        stats["signs"] = None
    return stats


def pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def num(value) -> str:
    return "—" if value is None else str(value)


def stats_markdown(stats: dict) -> str:
    road = stats["road"]
    motion = road["motion"]
    objects = road["telemetry_objects"]
    det = road["detector_pool_v7"] or {}
    lines = [
        f"# {stats['weather']}: data statistics",
        "",
        "Computed by `scripts/build_weather_views.py` from the files the links in",
        "`road/` and `signs/` point to. Raw numbers are in `stats.json`.",
        "",
        "## Road users (v7)",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| frames train / val | {road['frames']['train']} / {road['frames']['val']} |",
        f"| episodes | {road['episodes']} |",
        f"| boxes (YOLO labels) | {road['boxes']} |",
        f"| boxes per frame | {road['boxes_per_frame']} |",
        f"| empty frames | {pct(road['empty_frame_share'])} |",
        f"| ego mean speed | {num(motion.get('speed_mean_mps'))} m/s |",
        f"| ego stopped (< {STOPPED_MPS} m/s) | {pct(motion.get('stopped_share'))} |",
        f"| friction | {', '.join(motion.get('friction', [])) or '—'} |",
        f"| median object distance | {num(objects.get('distance_median_m'))} m |",
        f"| median pedestrian distance | {num(objects.get('pedestrian_distance_median_m'))} m |",
        f"| median box area | {num(objects.get('bbox_area_median_px'))} px² |",
        "",
        "Class mix:",
        "",
        "| class | boxes | share |",
        "|---|---|---|",
    ]
    for name in ROAD_NAMES:
        lines.append(f"| {name} | {road['classes'][name]} | {pct(road['class_share'][name])} |")
    if objects:
        lines += ["", "Object distance (telemetry, all classes / pedestrians):", "",
                  "| band | all | pedestrian |", "|---|---|---|"]
        for _, _, band in BANDS:
            lines.append(f"| {band} | {pct(objects['distance_bands'].get(band))} | "
                         f"{pct(objects['pedestrian_distance_bands'].get(band))} |")
    lines += ["", "Maps: " + ", ".join(f"{k} {v}" for k, v in road["maps"].items()) + "."]
    if det:
        lines += ["", "Detector `pool_v7` on this weather's frames of its own held-out",
                  "split (`eval/by_weather_pool_v7/by_weather.json`; the v7 val split",
                  "is not used, most of it is in pool_v7's training set):",
                  f"mAP50 {det['mAP50']}, mAP50-95 {det['mAP50_95']}, recall {det['recall']},",
                  f"{det['heldout_frames']} frames."]
    signs = stats["signs"]
    lines += ["", "## Signs and lights", ""]
    if signs is None:
        lines.append("The sign collection has no episodes in this weather.")
    else:
        lines += [
            "| quantity | value |",
            "|---|---|",
            f"| frames train / val | {signs['frames']['train']} / {signs['frames']['val']} |",
            f"| episodes | {signs['episodes']} |",
            f"| traffic_sign boxes | {signs['classes']['traffic_sign']} "
            f"({signs['per_frame'].get('traffic_sign', 0)} per frame) |",
            f"| traffic_light boxes | {signs['classes']['traffic_light']} "
            f"({signs['per_frame'].get('traffic_light', 0)} per frame) |",
            f"| frames without a sign or light | {pct(signs['empty_frame_share'])} |",
            "",
            "Maps: " + ", ".join(f"{k} {v}" for k, v in signs["maps"].items()) + ".",
        ]
    missing = {**{f"road {k}": v for k, v in road["links"]["missing"].items()},
               **({f"signs {k}": v for k, v in signs["links"]["missing"].items()}
                  if signs else {})}
    lines += ["", "## Missing source files", ""]
    lines.append(", ".join(f"{k}: {v}" for k, v in missing.items()) if missing
                 else "None: every frame has all of its files.")
    return "\n".join(lines) + "\n"


def flags_for(stats: dict, all_stats: list[dict]) -> list[str]:
    road = stats["road"]
    flags = []
    val = road["frames"]["val"]
    if val < 600:
        flags.append(f"small road val ({val} frames)")
    rare = road["class_share"]["cyclist"] + road["class_share"]["motorcycle"]
    if rare < 0.10:
        flags.append(f"few cyclists+motorcycles ({pct(rare)})")
    stopped = road["motion"].get("stopped_share")
    if stopped is not None and stopped > 0.30:
        flags.append(f"ego stopped {pct(stopped)} (> 30% gate)")
    if road["empty_frame_share"] > 0.20:
        flags.append(f"empty frames {pct(road['empty_frame_share'])} (> 20% gate)")
    det = road["detector_pool_v7"]
    if det:
        mean = sum(s["road"]["detector_pool_v7"]["mAP50"] for s in all_stats
                   if s["road"]["detector_pool_v7"]) / max(
            1, sum(1 for s in all_stats if s["road"]["detector_pool_v7"]))
        if det["mAP50"] < mean - 0.15:
            flags.append(f"detector mAP50 {det['mAP50']} far below the mean {mean:.3f}")
    if stats["signs"] is None:
        flags.append("no sign episodes")
    elif stats["signs"]["frames"]["val"] == 0:
        flags.append("no sign val episodes")
    return flags


def compare_markdown(all_stats: list[dict]) -> str:
    lines = [
        "# Weather comparison",
        "",
        "One row per weather, from each `<Weather>/stats.json`. Road frames are",
        "`data/datasets/v7`, sign frames `data/runs/stud-edem/signs_clean`. The",
        "detector columns are `pool_v7` on its own held-out split, per weather",
        "(the v7 val split is not used: most of it is in pool_v7's training set).",
        "Each weather rests on a handful of episodes, so the order of the non-fog",
        "weathers is not a finding. In DenseFog most boxes lie beyond the 12 m fog",
        "distance, so its low mAP is mostly invisible objects.",
        "",
        "## Road users",
        "",
        "| weather | frames | val | episodes | boxes/frame | empty | pedestrian | "
        "cyclist+moto | median dist | >25 m | stopped | mean speed | mAP50 | recall |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for stats in all_stats:
        road = stats["road"]
        objects = road["telemetry_objects"]
        det = road["detector_pool_v7"] or {}
        lines.append(
            f"| {stats['weather']} | {sum(road['frames'].values())} | {road['frames']['val']} | "
            f"{road['episodes']} | {road['boxes_per_frame']} | {pct(road['empty_frame_share'])} | "
            f"{pct(road['class_share']['pedestrian'])} | "
            f"{pct(road['class_share']['cyclist'] + road['class_share']['motorcycle'])} | "
            f"{num(objects.get('distance_median_m'))} m | "
            f"{pct(objects.get('distance_bands', {}).get('25m+'))} | "
            f"{pct(road['motion'].get('stopped_share'))} | "
            f"{num(road['motion'].get('speed_mean_mps'))} | "
            f"{num(det.get('mAP50'))} | {num(det.get('recall'))} |")
    lines += ["", "## Signs and lights", "",
              "| weather | frames | val | episodes | signs/frame | lights/frame | empty |",
              "|---|---|---|---|---|---|---|"]
    for stats in all_stats:
        signs = stats["signs"]
        if signs is None:
            lines.append(f"| {stats['weather']} | 0 | 0 | 0 | — | — | — |")
            continue
        lines.append(
            f"| {stats['weather']} | {sum(signs['frames'].values())} | {signs['frames']['val']} | "
            f"{signs['episodes']} | {signs['per_frame'].get('traffic_sign', 0)} | "
            f"{signs['per_frame'].get('traffic_light', 0)} | {pct(signs['empty_frame_share'])} |")
    lines += ["", "## Flags", ""]
    for stats in all_stats:
        flags = flags_for(stats, all_stats)
        lines.append(f"- **{stats['weather']}**: " + ("; ".join(flags) if flags else "none"))
    lines += [
        "",
        "Thresholds: val < 600 frames; cyclist+motorcycle < 10% of boxes; the",
        "collection gates of `carla status-collect --strict` (ego stopped <= 30%,",
        "empty frames <= 20%); detector mAP50 more than 0.15 below the mean.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    road_episodes = read_telemetry(ROAD)
    road_frames = split_frames(ROAD)
    sign_episodes = read_telemetry(SIGNS)
    sign_frames = split_frames(SIGNS)
    sign_stems = stems_with_signs(SIGNS)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    evaluation = read_eval(EVAL_HELDOUT)
    all_stats: list[dict] = []

    for weather in WEATHERS:
        view = OUT / weather
        (view / "samples").mkdir(parents=True, exist_ok=True)

        road_rows = {split: [] for split in ("train", "val")}
        for split, paths in road_frames.items():
            for path in paths:
                episode = episode_of(path.stem)
                if episode and episode in road_episodes \
                        and road_episodes[episode]["weather"] == weather:
                    road_rows[split].append((path, split))

        sign_rows = {split: [] for split in ("train", "val")}
        for split, paths in sign_frames.items():
            for path in paths:
                episode = episode_of(path.stem)
                if episode and episode in sign_episodes \
                        and sign_episodes[episode]["weather"] == weather:
                    sign_rows[split].append((path, split))

        road_train = write_list(view / "road_v7_train.txt", ROAD, road_rows["train"])
        road_val = write_list(view / "road_v7_val.txt", ROAD, road_rows["val"])
        sign_train = write_list(view / "signs_train.txt", SIGNS, sign_rows["train"])
        sign_val = write_list(view / "signs_val.txt", SIGNS, sign_rows["val"])

        (view / "road.yaml").write_text(yaml_for(ROAD, view, ROAD_NAMES, "road_v7"))

        # Samples: road first (RGB + depth), then signs.
        index = 1
        for path, split, map_name in pick_samples(ROAD, road_frames,
                                                  road_episodes, weather):
            stem = f"{index:02d}_{map_name}_{path.stem}"
            symlink(path, view / "samples" / f"{stem}.jpg")
            depth = ROAD / "depth" / split / f"{path.stem}_vis.png"
            if depth.exists():
                symlink(depth, view / "samples" / f"{stem}_depth.png")
            index += 1
        for path, split, map_name in pick_samples(SIGNS, sign_frames,
                                                  sign_episodes, weather,
                                                  per_map=1,
                                                  allowed=sign_stems)[:3]:
            stem = f"s{index:02d}_{map_name}_{path.stem}"
            symlink(path, view / "samples" / f"{stem}.jpg")
            index += 1

        road_maps = Counter()
        for split, rows in road_rows.items():
            for path, _ in rows:
                episode = episode_of(path.stem)
                if episode in road_episodes:
                    road_maps[road_episodes[episode]["map"]] += 1
        sign_maps = Counter()
        for split, rows in sign_rows.items():
            for path, _ in rows:
                episode = episode_of(path.stem)
                if episode in sign_episodes:
                    sign_maps[sign_episodes[episode]["map"]] += 1

        road_eps = {episode_of(p.stem) for rows in road_rows.values() for p, _ in rows}
        sign_eps = {episode_of(p.stem) for rows in sign_rows.values() for p, _ in rows}

        # Full trees of symlinks, one per source.
        road_paths = {split: [p for p, _ in rows] for split, rows in road_rows.items()}
        sign_paths = {split: [p for p, _ in rows] for split, rows in sign_rows.items()}
        road_farm = build_farm(ROAD, view / "road", road_paths, road_eps,
                               sign_labels=False)
        (view / "road" / "dataset.yaml").write_text(
            farm_yaml(view / "road", ROAD_NAMES, bool(road_paths["val"])))
        if sign_eps:
            sign_farm = build_farm(SIGNS, view / "signs", sign_paths, sign_eps,
                                   sign_labels=True)
            (view / "signs" / "dataset.yaml").write_text(
                farm_yaml(view / "signs", SIGN_NAMES, bool(sign_paths["val"])))
            # The old list-based config read road-user labels from
            # signs_clean/labels; point it at the tree with the sign boxes.
            (view / "signs.yaml").write_text(
                farm_yaml(view / "signs", SIGN_NAMES, bool(sign_paths["val"])))
        else:
            sign_farm = None
            if (view / "signs").exists():
                shutil.rmtree(view / "signs")
            if (view / "signs.yaml").exists():
                (view / "signs.yaml").unlink()

        stats = weather_stats(weather, road_paths, road_eps, road_maps, road_farm,
                              sign_paths, sign_eps, sign_maps, sign_farm, evaluation)
        (view / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
        (view / "STATS.md").write_text(stats_markdown(stats))
        all_stats.append(stats)

        lines = [
            f"# {weather}",
            "",
            "View over the shared datasets. Nothing here is a copy: `road/`,",
            "`signs/` and `samples/` hold relative symlinks and the `*.txt` files",
            "hold paths. Statistics for comparing weathers are in `STATS.md`",
            "(`stats.json`), and all weathers side by side in `../COMPARE.md`.",
            "",
            "```",
            f"{weather}/",
            "├── road/                  v7 road users, 5 classes",
            "│   ├── images/{train,val}/       RGB 1280x720 .jpg",
            "│   ├── labels/{train,val}/       YOLO boxes (pedestrian, cyclist, car, truck, motorcycle)",
            "│   ├── depth/{train,val}/        .npy float16 metres + _vis.png preview",
            "│   ├── lidar/{train,val}/        .bin point clouds",
            "│   ├── visualizations/{train,val}/  RGB with the boxes drawn",
            "│   ├── telemetry/                ego_/objects_/meta_epNNN of these episodes",
            "│   └── dataset.yaml",
            "├── signs/                 sign/light collection, 2 classes (traffic_sign, traffic_light)",
            "│   ├── ... same layout, labels are the sign boxes from signs_clean/signs/labels",
            "│   ├── meta.jsonl                link to the shared sign metadata (all weathers)",
            "│   └── dataset.yaml",
            "├── STATS.md, stats.json",
            "├── samples/               a few frames to look at",
            "└── road.yaml, signs.yaml, *.txt   older list-based configs",
            "```",
            "",
            "| source | split | frames | episodes |",
            "|---|---|---|---|",
            f"| road v7 | train | {road_train} | {len(road_eps)} |",
            f"| road v7 | val | {road_val} | |",
            f"| signs | train | {sign_train} | {len(sign_eps)} |",
            f"| signs | val | {sign_val} | |",
            "",
        ]
        if road_maps:
            lines += ["Maps in the road frames: " + ", ".join(
                f"{name} {count}" for name, count in road_maps.most_common()) + ".", ""]
        if sign_maps:
            lines += ["Maps in the sign frames: " + ", ".join(
                f"{name} {count}" for name, count in sign_maps.most_common()) + ".", ""]
        if not sign_train and not sign_val:
            lines += ["The sign collection has no episodes in this weather.", ""]
        lines += [
            "## Use",
            "",
            "```bash",
            "# evaluate the road detector on this weather only",
            f".venv/bin/python -c \"from ultralytics import YOLO; "
            f"YOLO('runs/stud-edem/train/pool_v7_yolo26s_s0/weights/best.pt')"
            f".val(data='data/datasets/by_weather/{weather}/road/dataset.yaml')\"",
            "",
            "# the same for the sign/light detector",
            f"YOLO('runs/stud-edem/train/signs_1280_s1/weights/best.pt')"
            f".val(data='data/datasets/by_weather/{weather}/signs/dataset.yaml')",
            "```",
            "",
            "`samples/` shows what the weather looks like: the `*_depth.png` files are",
            "the depth buffer in a turbo colour map, clipped at 40 m.",
            "",
        ]
        (view / "README.md").write_text("\n".join(lines))

        summary.append((weather, road_train + road_val, len(road_eps),
                        sign_train + sign_val, len(sign_eps)))

    index_lines = [
        "# Data by weather",
        "",
        "One directory per CARLA weather preset. Each holds `road/` and `signs/`,",
        "full dataset trees made of relative symlinks into the canonical datasets,",
        "with a YOLO `dataset.yaml` each, plus `STATS.md` with the data statistics",
        "of that weather. No file is copied. All weathers side by side, with flags",
        "for weak spots: [COMPARE.md](COMPARE.md).",
        "",
        "| weather | road frames | road episodes | sign frames | sign episodes |",
        "|---|---|---|---|---|",
    ]
    for weather, road_n, road_e, sign_n, sign_e in summary:
        index_lines.append(
            f"| [{weather}]({weather}/README.md) | {road_n} | {road_e} | "
            f"{sign_n} | {sign_e} |")
    index_lines += [
        "",
        "The weather of an episode comes from its telemetry and is constant for",
        "the whole episode. Road frames are `data/datasets/v7`; sign frames are",
        "`data/runs/stud-edem/signs_clean`. The superseded generations in",
        "`data/datasets/archive/` are not part of these views.",
        "",
        "Rebuild with `python scripts/build_weather_views.py`.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(index_lines))
    (OUT / "COMPARE.md").write_text(compare_markdown(all_stats))

    print(json.dumps({"views": len(summary), "out": str(OUT)}, indent=1))
    for row in summary:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
