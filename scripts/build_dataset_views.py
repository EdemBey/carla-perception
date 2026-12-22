#!/usr/bin/env python
"""build_dataset_views.py - derive training and evaluation views of a dataset.

Why this exists
---------------
Annotations in this project are 3D boxes projected through the camera and
filtered only by a depth-camera occlusion test. The depth camera is geometric,
so it is blind to fog and darkness: a box is produced whenever the object is
geometrically in view, even when there is nothing to see at those pixels. In
dataset_v6, 77% of DenseFog annotations lie beyond fog_distance = 12 m.

Supervising a detector on those boxes teaches it to predict objects with no
visual evidence. So the physical ground truth is kept intact and two derived
views are built instead:

  train-visible  training labels with physically invisible boxes removed.
                 Images are shared; only labels are filtered.
  val-bands      evaluation labels split by distance band (0-12, 12-25, 25+ m).
                 Used for RECALL per band, not for mAP (see the caveat below).

The source dataset is never modified. Output goes to runs/<user>/views/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.paths import run_dir  # noqa: E402

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
CLASS_NAMES = {
    0: "pedestrian",
    1: "cyclist",
    2: "car",
    3: "truck",
    4: "motorcycle",
}
STEM_RE = re.compile(r"^ep(\d+)_f(\d+)$")
MATCH_TOLERANCE_PX = 2
MAX_UNMATCHED_RATE = 0.02
EVIDENCE_THRESHOLDS = (10, 15, 20, 25, 30, 40)

# Decided cutoffs only. Every other preset keeps all boxes. Do not invent a
# night or rain cutoff without measuring it first; the evidence table printed by
# this script is what that decision should be based on.
WEATHER_MAX_DISTANCE_M: dict[str, float] = {
    "DenseFog": 15.0,
}

BANDS = (
    ("band_0_12", 0.0, 12.0),
    ("band_12_25", 12.0, 25.0),
    ("band_25_plus", 25.0, float("inf")),
)


# ── Telemetry index ──────────────────────────────────────────────────────────

def parse_stem(stem: str) -> tuple[int, int] | None:
    match = STEM_RE.match(stem)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def load_weather(dataset: Path) -> dict[int, str]:
    weather: dict[int, str] = {}
    for path in (dataset / "telemetry").glob("meta_ep*.json"):
        try:
            meta = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "episode" in meta and "weather" in meta:
            weather[int(meta["episode"])] = str(meta["weather"])
    return weather


def build_index(dataset: Path, episodes: set[int]) -> dict[tuple[int, int, int], list]:
    """Maps (episode, frame, class) to a list of (cx_px, cy_px, distance_m)."""
    index: dict[tuple[int, int, int], list[tuple[float, float, float]]] = defaultdict(list)
    telemetry = dataset / "telemetry"
    for episode in sorted(episodes):
        path = telemetry / f"objects_ep{episode:03d}.csv"
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            import csv
            for row in csv.DictReader(handle):
                try:
                    frame_id = int(row["frame_id"])
                    class_id = int(row["class_id"])
                    cx = (float(row["bbox_x1"]) + float(row["bbox_x2"])) / 2.0
                    cy = (float(row["bbox_y1"]) + float(row["bbox_y2"])) / 2.0
                    distance = float(row["distance_m"])
                except (KeyError, ValueError):
                    continue
                index[(episode, frame_id, class_id)].append((cx, cy, distance))
    return index


def label_centre(line: str) -> tuple[int, float, float] | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        class_id = int(parts[0])
        cx_px = float(parts[1]) * IMAGE_WIDTH
        cy_px = float(parts[2]) * IMAGE_HEIGHT
    except ValueError:
        return None
    return class_id, cx_px, cy_px


def match_distances(lines: list[str], candidates: list[tuple[float, float, float]]
                    ) -> tuple[list[float | None], int]:
    """Matches each label line to a telemetry distance.

    Returns one distance (or None) per line and the number of unmatched lines.
    Unmatched lines are kept by the caller: a broken join must not silently
    delete ground truth.
    """
    used = [False] * len(candidates)
    distances: list[float | None] = []
    unmatched = 0
    for line in lines:
        parsed = label_centre(line)
        if parsed is None:
            distances.append(None)
            unmatched += 1
            continue
        _, cx_px, cy_px = parsed
        best = None
        best_distance = float("inf")
        for position, (cx, cy, distance) in enumerate(candidates):
            if used[position]:
                continue
            separation = ((cx - cx_px) ** 2 + (cy - cy_px) ** 2) ** 0.5
            if separation < best_distance:
                best_distance = separation
                best = position
        if best is not None and best_distance <= MATCH_TOLERANCE_PX:
            used[best] = True
            distances.append(candidates[best][2])
        else:
            distances.append(None)
            unmatched += 1
    return distances, unmatched


# Parked vehicles are map props, not actors: since the annotation fix they are
# labelled, but they have no telemetry row to join. Their distance comes from
# the depth camera instead: the median planar depth over the central half of
# the box, turned into range along the ray through the box centre, plus a
# per-class offset (telemetry measures to the object centre from the ego, the
# depth camera to the visible surface from the lens). The offsets were fitted
# on matched moving vehicles of dataset_v8_fixedlabels; on a held-out half the
# error was 0.2-1.1 m and the 15 m cutoff decision agreed on 99.5-100% of boxes.
FOCAL_PX = IMAGE_WIDTH / 2.0  # FOV 90 degrees
DEPTH_OFFSET_M = {2: 3.19, 3: 3.92, 4: 1.68}


def depth_distance(depth_path: Path, line: str) -> float | None:
    """Distance of a vehicle box estimated from the depth camera, or None."""
    parts = line.split()
    try:
        class_id = int(parts[0])
        cx, cy, width_n, height_n = (float(value) for value in parts[1:5])
    except (IndexError, ValueError):
        return None
    if class_id not in DEPTH_OFFSET_M or not depth_path.exists():
        return None
    import numpy as np
    depth = np.load(depth_path, mmap_mode="r")
    height, width = depth.shape[:2]
    x1 = max(int((cx - width_n / 4) * width), 0)
    x2 = int((cx + width_n / 4) * width) + 1
    y1 = max(int((cy - height_n / 4) * height), 0)
    y2 = int((cy + height_n / 4) * height) + 1
    region = np.asarray(depth[y1:y2, x1:x2], dtype=np.float32)
    if region.size == 0:
        return None
    u = (cx - 0.5) * width / FOCAL_PX
    v = (cy - 0.5) * height / FOCAL_PX
    return float(np.median(region)) * (1.0 + u * u + v * v) ** 0.5 + DEPTH_OFFSET_M[class_id]


def fill_from_depth(dataset: Path, split: str, stem: str, lines: list[str],
                    distances: list[float | None]) -> int:
    """Fills unmatched vehicle distances in place; returns how many."""
    path = dataset / "depth" / split / f"{stem}.npy"
    resolved = 0
    for position, (line, distance) in enumerate(zip(lines, distances)):
        if distance is None:
            estimate = depth_distance(path, line)
            if estimate is not None:
                distances[position] = estimate
                resolved += 1
    return resolved


# ── View assembly ────────────────────────────────────────────────────────────

def ensure_outside_dataset(output: Path, dataset: Path) -> None:
    output = output.resolve()
    dataset = dataset.resolve()
    if output == dataset or dataset in output.parents:
        raise SystemExit(f"refusing to write inside the dataset: {output}")
    if "dataset_" in output.name:
        raise SystemExit(f"refusing to write to a dataset-named path: {output}")


def hardlink(src: Path, dst: Path) -> None:
    """Links a file into a view without letting the path escape it.

    A symlink is not enough: ultralytics resolves an image directory symlink to
    its target and then derives the label directory from the resolved path. A
    view whose images/val pointed at the source dataset silently evaluated the
    source labels instead of the view's. Hard links have no such indirection.
    """
    try:
        os.link(src, dst)
    except OSError:
        # Cross-device fallback. Copy, never symlink, for the reason above.
        shutil.copy2(src, dst)


def link_images(view: Path, dataset: Path, split: str,
                names: list[str] | None = None) -> int:
    target = view / "images" / split
    target.mkdir(parents=True, exist_ok=True)
    source = dataset / "images" / split
    if names is None:
        names = [path.name for path in source.glob("*.jpg")]
    for name in names:
        origin = source / name
        if origin.exists():
            hardlink(origin, target / name)
    return len(names)


def write_dataset_yaml(view: Path, train: str = "images/train") -> None:
    names = "\n".join(f"  {index}: {name}" for index, name in CLASS_NAMES.items())
    (view / "dataset.yaml").write_text(
        f"path: {view.resolve()}\n"
        f"train: {train}\n"
        f"val: images/val\n"
        f"names:\n{names}\n"
    )


def verify_label_resolution(view: Path, split: str = "val") -> None:
    """Mirrors the ultralytics rule: replace the last '/images/' with '/labels/'.

    The check is on the resolved path, so a view that leaks back to the source
    dataset fails here instead of producing a plausible-looking number.
    """
    sample = next(iter((view / "images" / split).glob("*.jpg")), None)
    if sample is None:
        raise SystemExit(f"no images in {view / 'images' / split}")
    resolved = sample.resolve()
    if view.resolve() not in resolved.parents:
        raise SystemExit(
            f"image {sample} resolves to {resolved}, outside the view {view}; "
            "the view would read from the source dataset"
        )
    label = view / "labels" / split / f"{sample.stem}.txt"
    if not label.exists():
        raise SystemExit(f"missing label {label} for image {sample}")


def write_readme(view: Path, title: str, body: str) -> None:
    (view / "README.md").write_text(f"# {title}\n\n{body}\n")


def build_train_visible(dataset: Path, output_root: Path,
                        cutoffs: dict[str, float]) -> None:
    view = output_root / "train-visible"
    if view.exists():
        shutil.rmtree(view)
    view.mkdir(parents=True)

    weather = load_weather(dataset)
    train_labels = dataset / "labels" / "train"
    stems = sorted(path.stem for path in train_labels.glob("*.txt"))
    episodes: set[int] = set()
    for stem in stems:
        parsed = parse_stem(stem)
        if parsed is not None:
            episodes.add(parsed[0])
    index = build_index(dataset, episodes)

    link_images(view, dataset, "train")
    link_images(view, dataset, "val")
    (view / "labels" / "train").mkdir(parents=True)
    (view / "labels" / "val").mkdir(parents=True)
    for name in (path.name for path in (dataset / "labels" / "val").glob("*.txt")):
        hardlink(dataset / "labels" / "val" / name, view / "labels" / "val" / name)

    evidence: dict[str, list[float]] = defaultdict(list)
    total_lines = 0
    unmatched_lines = 0
    depth_lines = 0
    dropped_lines = 0
    empty_files = 0
    written_files = 0

    for stem in stems:
        parsed = parse_stem(stem)
        if parsed is None:
            continue
        episode, frame_id = parsed
        lines = [line for line in (train_labels / f"{stem}.txt").read_text().splitlines() if line.strip()]

        cutoff = cutoffs.get(weather.get(episode, ""))
        kept: list[str] = []
        classes = {centre[0] for line in lines if (centre := label_centre(line)) is not None}
        for class_id in sorted(classes):
            ordered = [line for line in lines
                       if (centre := label_centre(line)) is not None and centre[0] == class_id]
            distances, unmatched = match_distances(
                ordered, index.get((episode, frame_id, class_id), []))
            from_depth = fill_from_depth(dataset, "train", stem, ordered, distances)
            depth_lines += from_depth
            unmatched_lines += unmatched - from_depth
            total_lines += len(ordered)
            for line, distance in zip(ordered, distances):
                if distance is not None:
                    evidence[weather.get(episode, "unknown")].append(distance)
                if cutoff is not None and distance is not None and distance > cutoff:
                    dropped_lines += 1
                    continue
                kept.append(line)

        # Lines that failed to parse are preserved verbatim.
        unparsed = [line for line in lines if label_centre(line) is None]
        kept.extend(unparsed)

        if not kept:
            empty_files += 1
        (view / "labels" / "train" / f"{stem}.txt").write_text("\n".join(kept))
        written_files += 1

    if total_lines and unmatched_lines / total_lines > MAX_UNMATCHED_RATE:
        raise SystemExit(
            f"unmatched label lines: {unmatched_lines}/{total_lines} "
            f"({100.0 * unmatched_lines / total_lines:.1f}%), above the "
            f"{100.0 * MAX_UNMATCHED_RATE:.0f}% limit; the telemetry join is "
            "broken and the view cannot be trusted"
        )

    print("\nDistance distribution of train boxes per weather preset")
    print(f"{'weather':<14}{'boxes':>8}" + "".join(f"{f'>{t}m':>9}" for t in EVIDENCE_THRESHOLDS))
    for preset in sorted(evidence, key=lambda name: -len(evidence[name])):
        values = evidence[preset]
        row = f"{preset:<14}{len(values):>8}"
        for threshold in EVIDENCE_THRESHOLDS:
            share = 100.0 * sum(1 for value in values if value > threshold) / max(len(values), 1)
            row += f"{share:8.1f}%"
        print(row)
    print(f"\ncutoffs applied: {cutoffs}")
    print(f"label files written: {written_files}")
    print(f"label lines total:   {total_lines}")
    print(f"label lines dropped: {dropped_lines} "
          f"({100.0 * dropped_lines / max(total_lines, 1):.2f}%)")
    print(f"distance from depth: {depth_lines} "
          f"({100.0 * depth_lines / max(total_lines, 1):.2f}%, parked vehicles)")
    print(f"unmatched lines:     {unmatched_lines} "
          f"({100.0 * unmatched_lines / max(total_lines, 1):.2f}%, kept)")
    print(f"frames with no box:  {empty_files} of {written_files} "
          f"({100.0 * empty_files / max(written_files, 1):.1f}%)")

    write_dataset_yaml(view)
    verify_label_resolution(view, "val")
    verify_label_resolution(view, "train")
    write_readme(
        view, "train-visible",
        "Training view. Images are symlinks to the source dataset; only the "
        "train labels are filtered.\n\n"
        f"Cutoffs applied (metres): {cutoffs or 'none'}.\n\n"
        "A box is dropped when its telemetry distance exceeds the cutoff for "
        "the weather preset of its episode. Vehicles with no telemetry row "
        "(parked cars, map props) take their distance from the depth camera. "
        "Boxes whose distance could not be "
        "resolved are KEPT: a broken join must not delete ground truth.\n\n"
        "A frame whose only objects were invisible becomes an empty label "
        "file. That is a correct negative in fog, not a defect.\n\n"
        "The val labels are symlinked unchanged: evaluation uses the physical "
        "ground truth.\n",
    )
    verify_label_resolution(view)


def build_val_bands(dataset: Path, output_root: Path) -> None:
    weather = load_weather(dataset)
    val_labels = dataset / "labels" / "val"
    stems = sorted(path.stem for path in val_labels.glob("*.txt"))
    episodes: set[int] = set()
    for stem in stems:
        parsed = parse_stem(stem)
        if parsed is not None:
            episodes.add(parsed[0])
    index = build_index(dataset, episodes)

    for name, low, high in BANDS:
        view = output_root / name
        if view.exists():
            shutil.rmtree(view)
        view.mkdir(parents=True)

        link_images(view, dataset, "val")

        # Bands are defined on the val split only. No train images are
        # duplicated: dataset.yaml points `train` at images/val, and an
        # evaluation with split="val" never reads it.
        band_dir = view / "labels" / "val"
        band_dir.mkdir(parents=True)

        total_lines = 0
        unmatched_lines = 0
        kept_lines = 0
        for stem in stems:
            parsed = parse_stem(stem)
            if parsed is None:
                continue
            episode, frame_id = parsed
            lines = [line for line in (val_labels / f"{stem}.txt").read_text().splitlines() if line.strip()]
            classes = {centre[0] for line in lines if (centre := label_centre(line)) is not None}
            kept: list[str] = []
            for class_id in sorted(classes):
                ordered = [line for line in lines
                           if (centre := label_centre(line)) is not None and centre[0] == class_id]
                distances, unmatched = match_distances(
                    ordered, index.get((episode, frame_id, class_id), []))
                unmatched_lines += unmatched - fill_from_depth(
                    dataset, "val", stem, ordered, distances)
                total_lines += len(ordered)
                for line, distance in zip(ordered, distances):
                    if distance is None:
                        # Fail-safe: keep it, the abort threshold guards us.
                        kept.append(line)
                        continue
                    if low <= distance < high:
                        kept.append(line)
            kept.extend(line for line in lines if label_centre(line) is None)
            kept_lines += len(kept)
            (band_dir / f"{stem}.txt").write_text("\n".join(kept))

        if total_lines and unmatched_lines / total_lines > MAX_UNMATCHED_RATE:
            raise SystemExit(
                f"{name}: unmatched label lines {unmatched_lines}/{total_lines} "
                f"({100.0 * unmatched_lines / total_lines:.1f}%) exceed the limit"
            )

        write_dataset_yaml(view, train="images/val")
        verify_label_resolution(view, "val")
        write_readme(
            view, name,
            f"Evaluation view for the distance band {low:g}-{high:g} m "
            "(val split only).\n\n"
            "CAVEAT, read before using this view: objects outside the band are "
            "absent from the labels, so a correct detection of an out-of-band "
            "object is scored as a false positive. Therefore mAP computed here "
            "is NOT comparable across bands.\n\n"
            "Use this view for RECALL per distance band, which is the quantity "
            "the report needs ('can the detector see a pedestrian at 25 m in "
            "fog'). Report full mAP only on the complete, unfiltered val set.\n",
        )
        print(f"{name}: {kept_lines} label lines kept of {total_lines}")

    print(f"\nval episodes: {len(episodes)}; weather presets present: {sorted(set(weather.values()))}")


def build_ood(dataset: Path, output_root: Path) -> None:
    """Puts every frame of a dataset into one val split, for OOD evaluation.

    A holdout collected with the normal pipeline still gets a train/val split by
    episode. For an out-of-distribution evaluation we want every frame, because
    the point is not a train/val comparison but "how does the model do on this
    map at all". All images are hard linked into images/val and all labels
    copied there, so nothing is dropped.
    """
    view = output_root / "ood"
    if view.exists():
        shutil.rmtree(view)
    view.mkdir(parents=True)
    (view / "images" / "val").mkdir(parents=True)
    (view / "labels" / "val").mkdir(parents=True)

    frames = 0
    lines = 0
    for split in ("train", "val"):
        images = dataset / "images" / split
        if not images.is_dir():
            continue
        for image in sorted(images.glob("*.jpg")):
            hardlink(image, view / "images" / "val" / image.name)
            label = dataset / "labels" / split / f"{image.stem}.txt"
            if label.exists():
                text = label.read_text()
                (view / "labels" / "val" / f"{image.stem}.txt").write_text(text)
                lines += len([line for line in text.splitlines() if line.strip()])
            else:
                (view / "labels" / "val" / f"{image.stem}.txt").write_text("")
            frames += 1

    if frames == 0:
        raise SystemExit(f"no images under {dataset}")

    write_dataset_yaml(view, train="images/val")
    verify_label_resolution(view, "val")
    write_readme(
        view, "ood",
        "Out-of-distribution evaluation view: every frame of the source dataset "
        "in a single val split.\n\n"
        "The source is a map that never contributed to training, so mAP here "
        "measures generalisation to an unseen environment, unlike the same-map "
        "validation in train-visible.\n",
    )
    print(f"ood: {frames} frames, {lines} label lines")


def build_val_visible(dataset: Path, output_root: Path,
                      cutoffs: dict[str, float]) -> None:
    """Val views restricted to objects that were visually available.

    One view per preset that HAS a cutoff, named ``weather_<Preset>_visible``.
    Labels are filtered per box by the same distance rule used for training, so
    the view answers a different question from ``weather_<Preset>``: not "what
    did the model find among everything that was there", but "what did it find
    among what it could plausibly see".

    Caveat: filtering removes boxes, so a correct detection of a removed object
    counts as a false positive. In DenseFog the model was trained with the same
    cutoff and largely does not predict those objects, which keeps the effect
    small, but the resulting mAP is still not directly comparable with the
    unfiltered view. Both numbers belong in the report.
    """
    weather = load_weather(dataset)
    val_labels = dataset / "labels" / "val"
    stems = sorted(path.stem for path in val_labels.glob("*.txt"))

    by_weather: dict[str, list[str]] = defaultdict(list)
    for stem in stems:
        parsed = parse_stem(stem)
        if parsed is None:
            continue
        preset = weather.get(parsed[0])
        if preset is None:
            continue
        by_weather[preset].append(stem)

    episodes: set[int] = {parsed[0] for stem in stems
                          if (parsed := parse_stem(stem)) is not None}
    index = build_index(dataset, episodes)

    for preset, cutoff in sorted(cutoffs.items()):
        frames = by_weather.get(preset)
        if not frames:
            continue
        view = output_root / f"weather_{preset}_visible"
        if view.exists():
            shutil.rmtree(view)
        view.mkdir(parents=True)

        link_images(view, dataset, "val", names=[f"{stem}.jpg" for stem in frames])
        (view / "labels" / "val").mkdir(parents=True)

        total_lines = 0
        unmatched_lines = 0
        kept_lines = 0
        for stem in frames:
            episode, frame_id = parse_stem(stem)
            lines = [line for line in (val_labels / f"{stem}.txt").read_text().splitlines()
                     if line.strip()]
            classes = {centre[0] for line in lines
                       if (centre := label_centre(line)) is not None}
            kept: list[str] = []
            for class_id in sorted(classes):
                ordered = [line for line in lines
                           if (centre := label_centre(line)) is not None
                           and centre[0] == class_id]
                distances, unmatched = match_distances(
                    ordered, index.get((episode, frame_id, class_id), []))
                unmatched_lines += unmatched - fill_from_depth(
                    dataset, "val", stem, ordered, distances)
                total_lines += len(ordered)
                for line, distance in zip(ordered, distances):
                    if distance is None:
                        kept.append(line)      # fail-safe: keep, never delete
                        continue
                    if distance <= cutoff:
                        kept.append(line)
            kept.extend(line for line in lines if label_centre(line) is None)
            kept_lines += len(kept)
            (view / "labels" / "val" / f"{stem}.txt").write_text("\n".join(kept))

        if total_lines and unmatched_lines / total_lines > MAX_UNMATCHED_RATE:
            raise SystemExit(
                f"{view.name}: unmatched label lines {unmatched_lines}/{total_lines} "
                f"({100.0 * unmatched_lines / total_lines:.1f}%) exceed the limit")

        write_dataset_yaml(view, train="images/val")
        verify_label_resolution(view, "val")
        write_readme(
            view, f"weather_{preset}_visible",
            f"DenseFog val view restricted to objects within {cutoff:g} m.\n\n"
            "This is the visible ground truth: the same distance rule that "
            "filtered the training labels. Compare it with the unfiltered "
            f"weather_{preset} view to separate 'the model cannot see it' from "
            "'the model was not asked to predict it'.\n\n"
            "CAVEAT: a correct detection of an object beyond the cutoff counts "
            "as a false positive here, because its label was removed. The "
            "resulting mAP is a lower bound on performance over visible "
            "objects, not an unbiased estimate.\n",
        )
        print(f"{view.name}: {kept_lines} label lines kept of {total_lines}")


def build_val_weather(dataset: Path, output_root: Path) -> None:
    """One view per weather preset, filtered by FRAME, not by box.

    Filtering whole frames keeps every box inside a kept frame, so mAP computed
    on these views is valid. That is the opposite of the band views, where
    filtering individual boxes makes out-of-band detections count as false
    positives.
    """
    weather = load_weather(dataset)
    val_labels = dataset / "labels" / "val"
    val_images = dataset / "images" / "val"
    stems = sorted(path.stem for path in val_labels.glob("*.txt"))

    by_weather: dict[str, list[str]] = defaultdict(list)
    missing_weather = 0
    for stem in stems:
        parsed = parse_stem(stem)
        if parsed is None:
            continue
        preset = weather.get(parsed[0])
        if preset is None:
            missing_weather += 1
            continue
        by_weather[preset].append(stem)

    if missing_weather:
        print(f"WARNING: {missing_weather} val frames have no weather in telemetry "
              "and are absent from every weather view", file=sys.stderr)

    total_frames = 0
    total_lines = 0
    for preset in sorted(by_weather):
        view = output_root / f"weather_{preset}"
        if view.exists():
            shutil.rmtree(view)
        view.mkdir(parents=True)

        # The weather view is a subset of the val split, so images are hard
        # linked one by one. dataset.yaml points `train` at images/val: an
        # evaluation with split="val" never reads it.
        link_images(view, dataset, "val",
                    names=[f"{stem}.jpg" for stem in by_weather[preset]])
        (view / "labels" / "val").mkdir(parents=True)

        frames = 0
        lines = 0
        for stem in by_weather[preset]:
            text = (val_labels / f"{stem}.txt").read_text()
            (view / "labels" / "val" / f"{stem}.txt").write_text(text)
            frames += 1
            lines += len([line for line in text.splitlines() if line.strip()])

        write_dataset_yaml(view, train="images/val")
        verify_label_resolution(view, "val")
        write_readme(
            view, f"weather_{preset}",
            f"Evaluation view holding only val frames recorded under the "
            f"{preset} preset.\n\n"
            "Filtering is per FRAME, so every box inside a kept frame is kept. "
            "mAP and precision on this view are valid.\n\n"
            "This is NOT the case for the band_* views: there the filtering is "
            "per box, so an out-of-band detection would score as a false "
            "positive and mAP is not defined. Use bands for recall only.\n\n"
            f"Frames: {frames}, label lines: {lines}.\n",
        )
        print(f"weather_{preset}: {frames} frames, {lines} label lines")
        total_frames += frames
        total_lines += lines

    print(f"\nweather views: {len(by_weather)}; "
          f"{total_frames} frames, {total_lines} label lines in total")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_cutoffs(values: list[str]) -> dict[str, float]:
    cutoffs = dict(WEATHER_MAX_DISTANCE_M)
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--cutoff expects WEATHER=METRES, got {value!r}")
        name, metres = value.split("=", 1)
        cutoffs[name.strip()] = float(metres)
    return cutoffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build filtered training and per-band evaluation views")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--view", action="append",
                        choices=("train-visible", "val-bands", "val-weather",
                                 "val-visible", "ood"),
                        help="repeatable; omit to build every view")
    parser.add_argument("--cutoff", action="append", default=[],
                        metavar="WEATHER=METRES",
                        help="override or add a per-weather annotation cutoff")
    parser.add_argument("--output", default=None,
                        help="output root; defaults to runs/<user>/views")
    args = parser.parse_args(argv)

    dataset = Path(args.dataset).resolve()
    if not (dataset / "labels").is_dir():
        raise SystemExit(f"no labels directory under {dataset}")

    output_root = Path(args.output) if args.output else run_dir("views")
    ensure_outside_dataset(output_root, dataset)
    output_root.mkdir(parents=True, exist_ok=True)

    views = args.view or ["train-visible", "val-bands", "val-weather"]
    if "train-visible" in views:
        build_train_visible(dataset, output_root, parse_cutoffs(args.cutoff))
    if "val-bands" in views:
        build_val_bands(dataset, output_root)
    if "val-weather" in views:
        build_val_weather(dataset, output_root)
    if "val-visible" in views:
        build_val_visible(dataset, output_root, parse_cutoffs(args.cutoff))
    if "ood" in views:
        build_ood(dataset, output_root)

    print(f"\nviews written to {output_root.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
