"""Offline safety metrics from the dataset telemetry.

The dataset already contains everything needed to describe *exposure* and
*encounters* without running the simulator again:

  telemetry/ego_epNNN.csv      ego position, speed, control per saved frame
  telemetry/objects_epNNN.csv  world position of every annotated object
  telemetry/meta_epNNN.json    map, weather, friction, frame/object counts

This script turns those files into the quantities a safety comparison needs:

  * exposure in kilometres, overall and per map / weather;
  * encounters with each class, and how many were inside the driving corridor;
  * minimum longitudinal gap and minimum time-to-collision per encounter;
  * distance at which an object first became visible (a detection-range proxy);
  * hard-braking events and speed distributions.

The important limit is stated in the output: the simulation provides
*mechanism-level* metrics (what the system saw, how much room it had), not
*outcome-level* crash rates. A few tens of kilometres cannot estimate crashes
per million kilometres.

Usage:
    python scripts/extract_metrics.py --dataset dataset_v4
    python scripts/extract_metrics.py --dataset dataset_v4 --out metrics
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.paths import run_dir  # noqa: E402

CORRIDOR_HALF_WIDTH_M = 1.75
NEAR_MISS_TTC_S = (1.0, 1.5, 2.0, 2.5)
HARD_BRAKE_MPS2 = 2.0
MIN_CLOSING_MPS = 0.1
MAX_SEGMENT_DT_S = 2.0
MAX_SEGMENT_STEP_M = 100.0


# ── Geometry and statistics ─────────────────────────────────────────────────

def relative_geometry(ego_x: float, ego_y: float, ego_yaw_deg: float,
                      obj_x: float, obj_y: float) -> tuple[float, float]:
    """Returns (longitudinal, lateral) offset of an object in the ego frame.

    CARLA is left-handed: yaw 0 points along +x, yaw 90 along +y. The forward
    unit vector is (cos yaw, sin yaw) and the right unit vector is
    (-sin yaw, cos yaw), so a positive lateral offset is to the right.
    """
    yaw = math.radians(ego_yaw_deg)
    dx = obj_x - ego_x
    dy = obj_y - ego_y
    longitudinal = dx * math.cos(yaw) + dy * math.sin(yaw)
    lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return longitudinal, lateral


def percentile(values: Iterable[float], q: float) -> float | None:
    """Linear-interpolated percentile; None for an empty input."""
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion, robust at small counts."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


# ── Reading telemetry ───────────────────────────────────────────────────────

def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def discover_episodes(telemetry_dir: Path) -> list[int]:
    episodes = []
    for path in telemetry_dir.glob("ego_ep*.csv"):
        stem = path.stem[len("ego_ep"):]
        try:
            episodes.append(int(stem))
        except ValueError:
            continue
    return sorted(episodes)


def load_episode(telemetry_dir: Path, episode: int) -> dict:
    stem = f"ep{episode:03d}"
    meta_path = telemetry_dir / f"meta_{stem}.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            meta = {}
    ego = _rows(telemetry_dir / f"ego_{stem}.csv")
    # A chunk restart can kill the process before meta_*.json is written. The
    # ego CSV still carries map and weather in every row, so use it as a
    # fallback instead of silently creating an "unknown" group.
    if ego:
        if not meta.get("map"):
            meta["map"] = ego[0].get("map", "")
        if not meta.get("weather"):
            meta["weather"] = ego[0].get("weather", "")
    return {
        "episode": episode,
        "ego": ego,
        "objects": _rows(telemetry_dir / f"objects_{stem}.csv"),
        "meta": meta,
    }


# ── Per-episode analysis ────────────────────────────────────────────────────

def analyse_episode(episode_data: dict) -> dict:
    """Computes exposure, encounters and braking events for one episode."""
    ego_rows = episode_data["ego"]
    object_rows = episode_data["objects"]
    meta = episode_data["meta"]

    ego_by_frame = {row["frame_id"]: row for row in ego_rows}

    distance_m = 0.0
    hard_brakes = 0
    speeds: list[float] = []
    previous = None
    for row in ego_rows:
        speed = _float(row, "speed_mps")
        speeds.append(speed)
        if previous is not None:
            dt = _float(row, "sim_time") - _float(previous, "sim_time")
            step = math.hypot(
                _float(row, "x") - _float(previous, "x"),
                _float(row, "y") - _float(previous, "y"),
            )
            if 0.0 < dt <= MAX_SEGMENT_DT_S and step <= MAX_SEGMENT_STEP_M:
                distance_m += step
                deceleration = (_float(previous, "speed_mps") - speed) / dt
                if deceleration > HARD_BRAKE_MPS2:
                    hard_brakes += 1
        previous = row

    tracks: dict[str, list[dict]] = defaultdict(list)
    for row in object_rows:
        ego = ego_by_frame.get(row["frame_id"])
        if ego is None:
            continue
        longitudinal, lateral = relative_geometry(
            _float(ego, "x"), _float(ego, "y"), _float(ego, "yaw"),
            _float(row, "world_x"), _float(row, "world_y"),
        )
        tracks[row["actor_id"]].append({
            "time": _float(row, "sim_time"),
            "longitudinal": longitudinal,
            "lateral": lateral,
            "class_id": int(_float(row, "class_id", -1)),
        })

    encounters: list[dict] = []
    for actor_id, points in tracks.items():
        points.sort(key=lambda item: item["time"])
        ahead = [p for p in points if p["longitudinal"] > 0.0]
        if not ahead:
            continue

        in_path = [p for p in ahead if abs(p["lateral"]) <= CORRIDOR_HALF_WIDTH_M]
        minimum_gap = min(p["longitudinal"] for p in in_path) if in_path else None
        minimum_ttc = None
        for first, second in zip(in_path, in_path[1:]):
            dt = second["time"] - first["time"]
            if not 0.0 < dt <= MAX_SEGMENT_DT_S:
                continue
            closing = (first["longitudinal"] - second["longitudinal"]) / dt
            if closing > MIN_CLOSING_MPS and second["longitudinal"] > 0.0:
                ttc = second["longitudinal"] / closing
                if minimum_ttc is None or ttc < minimum_ttc:
                    minimum_ttc = ttc

        encounters.append({
            "episode": episode_data["episode"],
            "actor_id": int(actor_id),
            "class_id": points[0]["class_id"],
            "frames": len(points),
            "in_path_frames": len(in_path),
            "in_path": bool(in_path),
            "first_seen_gap_m": ahead[0]["longitudinal"],
            "min_gap_m": minimum_gap,
            "min_ttc_s": minimum_ttc,
            "min_abs_lateral_m": min(abs(p["lateral"]) for p in ahead),
        })

    return {
        "episode": episode_data["episode"],
        "map": meta.get("map", ""),
        "weather": meta.get("weather", ""),
        "friction": meta.get("friction"),
        "frames": len(ego_rows),
        "distance_m": distance_m,
        "hard_brakes": hard_brakes,
        "speeds": speeds,
        "encounters": encounters,
    }


# ── Aggregation ─────────────────────────────────────────────────────────────

def _summary_block(episodes: list[dict], encounters: list[dict]) -> dict:
    distance_km = sum(ep["distance_m"] for ep in episodes) / 1000.0
    in_path = [enc for enc in encounters if enc["in_path"]]
    gaps = [enc["min_gap_m"] for enc in in_path if enc["min_gap_m"] is not None]
    ttcs = [enc["min_ttc_s"] for enc in encounters if enc["min_ttc_s"] is not None]
    first_seen = [enc["first_seen_gap_m"] for enc in encounters]

    near_miss = {
        f"ttc_le_{threshold:g}s": sum(
            1 for value in ttcs if value <= threshold
        )
        for threshold in NEAR_MISS_TTC_S
    }

    return {
        "episodes": len(episodes),
        "frames": sum(ep["frames"] for ep in episodes),
        "distance_km": round(distance_km, 3),
        "encounters": len(encounters),
        "in_path_encounters": len(in_path),
        "encounters_per_km": round(len(encounters) / distance_km, 2) if distance_km else None,
        "in_path_per_km": round(len(in_path) / distance_km, 2) if distance_km else None,
        "hard_brakes": sum(ep["hard_brakes"] for ep in episodes),
        "hard_brakes_per_km": (
            round(sum(ep["hard_brakes"] for ep in episodes) / distance_km, 2)
            if distance_km else None
        ),
        "near_miss": near_miss,
        "min_gap_m": {
            "p50": _round(percentile(gaps, 0.50)),
            "p10": _round(percentile(gaps, 0.10)),
            "min": _round(min(gaps) if gaps else None),
        },
        "min_ttc_s": {
            "p50": _round(percentile(ttcs, 0.50)),
            "p10": _round(percentile(ttcs, 0.10)),
            "min": _round(min(ttcs) if ttcs else None),
        },
        "first_seen_gap_m": {
            "p50": _round(percentile(first_seen, 0.50)),
            "p90": _round(percentile(first_seen, 0.90)),
        },
        "speed_mps": {
            "mean": _round(_mean([s for ep in episodes for s in ep["speeds"]])),
            "p50": _round(percentile([s for ep in episodes for s in ep["speeds"]], 0.50)),
            "p95": _round(percentile([s for ep in episodes for s in ep["speeds"]], 0.95)),
            "max": _round(max((s for ep in episodes for s in ep["speeds"]), default=None)),
        },
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _group(episodes: list[dict], encounters: list[dict], key: str) -> dict:
    groups: dict[str, tuple[list[dict], list[dict]]] = defaultdict(lambda: ([], []))
    episode_group = {ep["episode"]: ep.get(key, "") for ep in episodes}
    for episode in episodes:
        groups[episode.get(key, "")][0].append(episode)
    for encounter in encounters:
        groups[episode_group.get(encounter["episode"], "")][1].append(encounter)
    return {
        name: _summary_block(group_episodes, group_encounters)
        for name, (group_episodes, group_encounters) in sorted(groups.items())
    }


def build_report(dataset_dir: Path, out_dir: Path) -> dict:
    telemetry_dir = dataset_dir / "telemetry"
    episodes_data = [load_episode(telemetry_dir, episode)
                     for episode in discover_episodes(telemetry_dir)]
    episodes_data = [episode for episode in episodes_data if episode["ego"]]
    analysed = [analyse_episode(episode) for episode in episodes_data]
    encounters = [encounter for episode in analysed for encounter in episode["encounters"]]

    class_names = {0: "pedestrian", 1: "cyclist", 2: "car", 3: "truck", 4: "motorcycle"}
    by_class = defaultdict(list)
    for encounter in encounters:
        by_class[class_names.get(encounter["class_id"], str(encounter["class_id"]))].append(encounter)

    summary = {
        "dataset": str(dataset_dir),
        "overall": _summary_block(analysed, encounters),
        "by_weather": _group(analysed, encounters, "weather"),
        "by_map": _group(analysed, encounters, "map"),
        "by_class": {
            name: {
                "encounters": len(items),
                "in_path": sum(1 for item in items if item["in_path"]),
                "min_gap_p10": _round(percentile(
                    [item["min_gap_m"] for item in items if item["min_gap_m"] is not None], 0.10)),
                "min_ttc_p10": _round(percentile(
                    [item["min_ttc_s"] for item in items if item["min_ttc_s"] is not None], 0.10)),
                "first_seen_p50": _round(percentile(
                    [item["first_seen_gap_m"] for item in items], 0.50)),
            }
            for name, items in sorted(by_class.items())
        },
        "notes": [
            "Exposure is kilometres of ego travel inside saved episodes.",
            "TTC uses the longitudinal gap and its frame-to-frame rate of change.",
            "first_seen_gap_m is a detection-range proxy, not a detector measurement.",
            "Crash rates per million km are not estimated: the exposure is too small.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    _write_encounters(out_dir / "encounters.csv", encounters)
    _write_groups(out_dir / "per_weather.csv", summary["by_weather"])
    _write_groups(out_dir / "per_map.csv", summary["by_map"])
    (out_dir / "report.md").write_text(_markdown(summary))
    return summary


def _write_encounters(path: Path, encounters: list[dict]) -> None:
    fields = [
        "episode", "actor_id", "class_id", "frames", "in_path_frames", "in_path",
        "first_seen_gap_m", "min_gap_m", "min_ttc_s", "min_abs_lateral_m",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for encounter in encounters:
            writer.writerow({key: encounter.get(key) for key in fields})


def _write_groups(path: Path, groups: dict) -> None:
    fields = [
        "group", "episodes", "frames", "distance_km", "encounters",
        "in_path_encounters", "encounters_per_km", "hard_brakes_per_km",
        "min_gap_p10_m", "min_ttc_p10_s", "first_seen_p50_m",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, block in groups.items():
            writer.writerow({
                "group": name,
                "episodes": block["episodes"],
                "frames": block["frames"],
                "distance_km": block["distance_km"],
                "encounters": block["encounters"],
                "in_path_encounters": block["in_path_encounters"],
                "encounters_per_km": block["encounters_per_km"],
                "hard_brakes_per_km": block["hard_brakes_per_km"],
                "min_gap_p10_m": block["min_gap_m"]["p10"],
                "min_ttc_p10_s": block["min_ttc_s"]["p10"],
                "first_seen_p50_m": block["first_seen_gap_m"]["p50"],
            })


def _markdown(summary: dict) -> str:
    overall = summary["overall"]
    lines = [
        "# Simulation safety metrics",
        "",
        "Generated from dataset telemetry. Mechanism-level metrics only: the",
        "exposure is too small to estimate crashes per million kilometres.",
        "",
        f"- Episodes: **{overall['episodes']}**",
        f"- Frames: **{overall['frames']}**",
        f"- Exposure: **{overall['distance_km']} km**",
        f"- Encounters: **{overall['encounters']}** "
        f"({overall['encounters_per_km']} per km)",
        f"- In-corridor encounters: **{overall['in_path_encounters']}** "
        f"({overall['in_path_per_km']} per km)",
        f"- Hard braking: **{overall['hard_brakes']}** "
        f"({overall['hard_brakes_per_km']} per km)",
        "",
        "## Near misses",
        "",
        "| Threshold | Count |",
        "|---|---|",
    ]
    for name, value in overall["near_miss"].items():
        lines.append(f"| {name} | {value} |")

    lines += [
        "",
        "## By weather",
        "",
        "| Weather | km | Encounters | In path | Hard brakes/km | min TTC p10 (s) |",
        "|---|---|---|---|---|---|",
    ]
    for name, block in summary["by_weather"].items():
        lines.append(
            f"| {name} | {block['distance_km']} | {block['encounters']} | "
            f"{block['in_path_encounters']} | {block['hard_brakes_per_km']} | "
            f"{block['min_ttc_s']['p10']} |"
        )

    lines += [
        "",
        "## By class",
        "",
        "| Class | Encounters | In path | min gap p10 (m) | min TTC p10 (s) | first seen p50 (m) |",
        "|---|---|---|---|---|---|",
    ]
    for name, block in summary["by_class"].items():
        lines.append(
            f"| {name} | {block['encounters']} | {block['in_path']} | "
            f"{block['min_gap_p10']} | {block['min_ttc_p10']} | {block['first_seen_p50']} |"
        )

    lines += [
        "",
        "## Limits",
        "",
        "- `first_seen_gap_m` is a geometry proxy for detection range: the object",
        "  was annotated at that distance, not necessarily detected by a model.",
        "- TTC is derived from the annotated 3D position, not from the detector.",
        "- Crash rates are not reported. See `report/assets/COMPARISON_METRICS.md`.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline metrics from dataset telemetry")
    parser.add_argument("--dataset", default="dataset_v4")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out) if args.out else run_dir("metrics")
    summary = build_report(dataset_dir, out_dir)
    print(json.dumps(summary["overall"], indent=2))
    print(f"output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
