"""Quick status of a collection run from telemetry and labels.

Shows how far the collection got, how much road it covered, whether the ego
actually moves, whether pedestrians move, the class balance, the empty-frame
share, and whether completed episodes have matching telemetry and labels.

The last check is the one that caught the dataset_v5 corruption: two chunks
reused the same episode numbers, so images and telemetry came from different
runs.

Usage:
    python scripts/collection_status.py
    python scripts/collection_status.py --recent 20
    python scripts/collection_status.py --dataset dataset_v5 --strict
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

STATIONARY_M = 0.5
STATIONARY_MIN_S = 3.0
NEAR_M = 30.0
CLASS_NAMES = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}


def _episode_number(path: Path) -> int:
    return int(path.stem.split("ep")[-1])


def _episode_from_stem(stem: str) -> int | None:
    if not stem.startswith("ep"):
        return None
    try:
        return int(stem[2:].split("_", 1)[0])
    except ValueError:
        return None


def _relative_geometry(ego_x: float, ego_y: float, ego_yaw_deg: float,
                       obj_x: float, obj_y: float) -> tuple[float, float]:
    """Longitudinal and lateral offset of an object in the ego frame."""
    yaw = math.radians(ego_yaw_deg)
    dx = obj_x - ego_x
    dy = obj_y - ego_y
    return (
        dx * math.cos(yaw) + dy * math.sin(yaw),
        -dx * math.sin(yaw) + dy * math.cos(yaw),
    )


def analyse(dataset: Path, recent: int | None = None) -> dict:
    telemetry = dataset / "telemetry"
    ego_files = sorted(telemetry.glob("ego_ep*.csv"), key=_episode_number)
    if recent:
        ego_files = ego_files[-recent:]

    frames = 0
    distance_m = 0.0
    episodes = 0
    last_episode = None
    last_time = None
    stopped_frames = 0
    pedestrian_tracks = 0
    stationary = 0
    stationary_near = 0
    stationary_in_path = 0
    episode_ids: set[int] = set()
    episode_rows: dict[int, int] = {}

    for ego_path in ego_files:
        episode = _episode_number(ego_path)
        with ego_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        episodes += 1
        episode_ids.add(episode)
        episode_rows[episode] = len(rows)
        last_episode = episode
        ego_by_frame = {row["frame_id"]: row for row in rows}

        previous = None
        for row in rows:
            frames += 1
            time = float(row["sim_time"])
            last_time = time
            if float(row["speed_mps"]) < 0.5:
                stopped_frames += 1
            if previous is not None:
                dt = time - previous[0]
                step = math.hypot(
                    float(row["x"]) - previous[1],
                    float(row["y"]) - previous[2],
                )
                if 0.0 < dt <= 2.0 and step <= 100.0:
                    distance_m += step
            previous = (time, float(row["x"]), float(row["y"]))

        objects_path = telemetry / f"objects_ep{episode:03d}.csv"
        if not objects_path.exists():
            continue

        tracks: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
        in_path_tracks: set[str] = set()
        with objects_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("class_id") != "0":
                    continue
                ego_row = ego_by_frame.get(row["frame_id"])
                if ego_row is not None:
                    longitudinal, lateral = _relative_geometry(
                        float(ego_row["x"]), float(ego_row["y"]),
                        float(ego_row["yaw"]),
                        float(row["world_x"]), float(row["world_y"]),
                    )
                    if longitudinal > 0.0 and abs(lateral) <= 1.75:
                        in_path_tracks.add(row["actor_id"])
                tracks[row["actor_id"]].append((
                    float(row["sim_time"]),
                    float(row["world_x"]),
                    float(row["world_y"]),
                    float(row["distance_m"]),
                ))

        for actor_id, points in tracks.items():
            if len(points) < 2:
                continue
            pedestrian_tracks += 1
            first, last = points[0], points[-1]
            span = last[0] - first[0]
            moved = math.hypot(last[1] - first[1], last[2] - first[2])
            if span > STATIONARY_MIN_S and moved < STATIONARY_M:
                stationary += 1
                if actor_id in in_path_tracks:
                    stationary_in_path += 1
                if min(point[3] for point in points) < NEAR_M:
                    stationary_near += 1

    labels_dir = dataset / "labels"
    class_counts: dict[int, int] = defaultdict(int)
    empty_labels = 0
    label_frames = 0
    label_frames_by_episode: dict[int, int] = defaultdict(int)
    if labels_dir.is_dir():
        for path in labels_dir.glob("*/*.txt"):
            episode = _episode_from_stem(path.stem)
            if episode is None or episode not in episode_ids:
                continue
            label_frames += 1
            label_frames_by_episode[episode] += 1
            with path.open() as handle:
                lines = [line for line in handle.read().splitlines() if line.strip()]
            if not lines:
                empty_labels += 1
            for line in lines:
                try:
                    class_counts[int(line.split()[0])] += 1
                except (ValueError, IndexError):
                    continue

    total_objects = sum(class_counts.values())
    pedestrian_objects = class_counts.get(0, 0)
    pedestrian_share = pedestrian_objects / total_objects if total_objects else None
    empty_share = empty_labels / label_frames if label_frames else None

    completed: set[int] = set()
    if telemetry.is_dir():
        for path in telemetry.glob("meta_ep*.json"):
            try:
                completed.add(int(path.stem.split("ep")[-1]))
            except ValueError:
                continue

    frame_mismatch = []
    for episode in sorted(completed & episode_ids):
        labels_for_episode = label_frames_by_episode.get(episode, 0)
        if labels_for_episode != episode_rows.get(episode, 0):
            frame_mismatch.append({
                "episode": episode,
                "telemetry": episode_rows.get(episode, 0),
                "labels": labels_for_episode,
            })

    return {
        "dataset": str(dataset),
        "episodes": episodes,
        "frames": frames,
        "distance_km": round(distance_m / 1000.0, 3),
        "last_episode": last_episode,
        "last_sim_time_s": None if last_time is None else round(last_time, 1),
        "stopped_frames": stopped_frames,
        "stopped_share": round(stopped_frames / frames, 3) if frames else None,
        "pedestrian_tracks": pedestrian_tracks,
        "stationary": stationary,
        "stationary_share": (
            round(stationary / pedestrian_tracks, 3) if pedestrian_tracks else None
        ),
        "stationary_in_path": stationary_in_path,
        "stationary_in_path_share": (
            round(stationary_in_path / pedestrian_tracks, 3)
            if pedestrian_tracks else None
        ),
        "stationary_within_30m": stationary_near,
        "label_frames": label_frames,
        "empty_labels": empty_labels,
        "empty_share": None if empty_share is None else round(empty_share, 3),
        "class_counts": {
            CLASS_NAMES.get(key, str(key)): value
            for key, value in sorted(class_counts.items())
        },
        "pedestrian_share": (
            None if pedestrian_share is None else round(pedestrian_share, 3)
        ),
        "frame_mismatch": frame_mismatch,
    }


def latest_log_line() -> str | None:
    logs = sorted(Path("logs").glob("chunked_*.log"))
    if not logs:
        return None
    path = logs[-1]
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 8192))
            data = handle.read().decode("utf-8", "replace")
    except OSError:
        return None
    lines = [line.strip() for line in data.replace("\r", "\n").splitlines()
             if line.strip()]
    return lines[-1] if lines else None


def format_status(stats: dict, log_line: str | None = None) -> str:
    share = stats["stationary_share"]
    share_text = "n/a" if share is None else f"{share * 100:.1f}%"
    in_path = stats.get("stationary_in_path_share")
    in_path_text = "n/a" if in_path is None else f"{in_path * 100:.1f}%"
    stopped = stats.get("stopped_share")
    stopped_text = "n/a" if stopped is None else f"{stopped * 100:.1f}%"
    empty = stats.get("empty_share")
    empty_text = "n/a" if empty is None else f"{empty * 100:.1f}%"
    pedestrian = stats.get("pedestrian_share")
    pedestrian_text = "n/a" if pedestrian is None else f"{pedestrian * 100:.1f}%"
    classes = stats.get("class_counts", {})
    total = sum(classes.values()) or 1
    class_text = ", ".join(
        f"{name} {count / total:.0%}" for name, count in classes.items()
    ) or "n/a"
    lines = [
        f"dataset:   {stats['dataset']}",
        f"episodes:  {stats['episodes']}",
        f"frames:    {stats['frames']}",
        f"distance:  {stats['distance_km']} km",
        f"last:      episode {stats['last_episode']}, "
        f"sim time {stats['last_sim_time_s']} s",
        f"ego:       stopped {stopped_text} of frames",
        f"pedestrians: {stats['pedestrian_tracks']} tracks, "
        f"stationary {stats['stationary']} ({share_text}), "
        f"in path {stats['stationary_in_path']} ({in_path_text}), "
        f"within 30 m {stats['stationary_within_30m']}",
        f"classes:   {class_text} (pedestrian {pedestrian_text})",
        f"empty:     {empty_text} of frames",
        f"integrity: {len(stats.get('frame_mismatch', []))} mismatched "
        f"completed episodes",
    ]
    if log_line:
        lines.append(f"log:       {log_line}")
    if stopped is not None and stopped > 0.35:
        lines.append(
            "WARN: the ego is stopped in more than 35% of frames; "
            "check max_standstill_s and the traffic around the spawn point"
        )
    if in_path is not None and in_path > 0.05:
        lines.append(
            "WARN: more than 5% of pedestrian tracks are stationary in the "
            "ego path; check pedestrians_ahead in the collection config"
        )
    if empty is not None and empty > 0.25:
        lines.append("WARN: more than 25% of frames have no annotations")
    if pedestrian is not None and pedestrian < 0.2:
        lines.append("WARN: pedestrians are less than 20% of annotated objects")
    if stats.get("frame_mismatch"):
        lines.append(
            "FAIL: telemetry and labels disagree in completed episodes; "
            "the dataset is corrupted"
        )
    return "\n".join(lines)


def is_healthy(stats: dict, max_stopped: float = 0.35,
               max_stationary: float = 0.05, max_empty: float = 0.25,
               min_pedestrian: float = 0.2) -> bool:
    """Collection quality gate used by `carla status-collect --strict`."""
    if stats.get("frame_mismatch"):
        return False
    stopped = stats.get("stopped_share")
    stationary = stats.get("stationary_in_path_share")
    empty = stats.get("empty_share")
    pedestrian = stats.get("pedestrian_share")
    if stopped is not None and stopped > max_stopped:
        return False
    if stationary is not None and stationary > max_stationary:
        return False
    if empty is not None and empty > max_empty:
        return False
    if pedestrian is not None and pedestrian < min_pedestrian:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Collection status from telemetry")
    parser.add_argument("--dataset", default="dataset_v4")
    parser.add_argument("--recent", type=int, default=None,
                        help="only the last N episodes")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 if the collection quality gate fails")
    args = parser.parse_args()

    stats = analyse(Path(args.dataset), args.recent)
    print(format_status(stats, latest_log_line()))
    if args.strict and not is_healthy(stats):
        print("FAIL: collection quality gate", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
