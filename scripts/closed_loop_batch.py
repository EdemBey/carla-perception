"""Batch runner for the closed-loop braking scenarios.

Runs a grid of speeds, weather presets, pedestrian behaviours and injected
faults, then aggregates the runs into proportions with Wilson intervals:

  * stopped without collision;
  * collision;
  * false stop (no obstacle present, yet the ego braked);
  * miss (an obstacle was present, the ego never braked, and it either hit it
    or passed within 2 m).

The grid is deliberately small. A batch is meant to be re-run after a change of
model or policy, not to produce crash rates: the exposure is a few kilometres.

Usage:
    python scripts/closed_loop_batch.py --detector oracle
    python scripts/closed_loop_batch.py --detector model --model models/best.pt \
        --speeds 5,10,15 --weathers ClearNoon,HardRain
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from closed_loop import Scenario, run_scenario  # noqa: E402
from extract_metrics import wilson_interval  # noqa: E402
from carla_utils.paths import run_dir  # noqa: E402


def parse_list(value: str, cast=str) -> list:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def build_grid(args: argparse.Namespace) -> list[Scenario]:
    scenarios: list[Scenario] = []
    for speed in parse_list(args.speeds, float):
        for weather in parse_list(args.weathers):
            for pedestrian in parse_list(args.pedestrians):
                for fault in parse_list(args.faults):
                    scenarios.append(Scenario(
                        detector=args.detector,
                        model=args.model,
                        speed=speed,
                        distance=args.distance,
                        map=args.map,
                        weather=weather,
                        pedestrian=pedestrian,
                        obstacle="pedestrian",
                        fault=fault,
                        fault_at=args.fault_at,
                        brake_scale=args.brake_scale,
                        miss_seconds=args.miss_seconds,
                        fault_gap=args.fault_gap,
                        traffic_profile=args.traffic_profile,
                        traffic_count=args.traffic_count,
                        max_seconds=args.max_seconds,
                        seed=args.seed,
                        policy=args.policy,
                        runup=args.runup,
                        stop_after_pass=args.stop_after_pass,
                        image_size=args.imgsz,
                        confidence=args.confidence,
                        detector_device=args.detector_device,
                        trigger_distance_m=args.trigger_distance,
                        stepout_entry_ttc_s=args.stepout_entry_ttc,
                        stand_seconds=args.stand_seconds,
                        no_occluder=args.no_occluder,
                        corridor_prediction=args.corridor_prediction,
                        latency_ms=args.latency_ms,
                        pedestrian_blueprint=args.pedestrian_blueprint,
                        range_source=args.range_source,
                        stereo_baseline_m=args.stereo_baseline,
                        speed_bias=args.speed_bias,
                        speed_noise_mps=args.speed_noise,
                        occluder_blueprint=args.occluder_blueprint,
                        occluder_offset_m=args.occluder_offset,
                        save_first_object_frame=args.save_first_object_frame,
                        corridor_half_width_m=args.corridor,
                        tire_friction=args.tire_friction,
                        ego_autopilot=args.ego_autopilot,
                        visibility_m=args.visibility,
                    ))
            if args.control:
                scenarios.append(Scenario(
                    detector=args.detector,
                    model=args.model,
                    speed=speed,
                    distance=args.distance,
                    map=args.map,
                    weather=weather,
                    pedestrian="standing",
                    obstacle="none",
                    fault="none",
                    traffic_profile=args.traffic_profile,
                    traffic_count=args.traffic_count,
                    max_seconds=args.control_seconds,
                    seed=args.seed,
                    policy=args.policy,
                    runup=args.runup,
                    stop_after_pass=args.stop_after_pass,
                    image_size=args.imgsz,
                    confidence=args.confidence,
                    detector_device=args.detector_device,
                    trigger_distance_m=args.trigger_distance,
                    corridor_half_width_m=args.corridor,
                    tire_friction=args.tire_friction,
                    ego_autopilot=args.ego_autopilot,
                    visibility_m=args.visibility,
                ))

    # Repeats vary the ego spawn point and the traffic manager seed. They are
    # replicates of the scenario, not of the world's noise, so the aggregate
    # reports them as n runs of one cell, not as independent trials.
    if args.repeats > 1:
        scenarios = [replace(scenario, seed=scenario.seed + index)
                     for index in range(args.repeats)
                     for scenario in scenarios]
    return scenarios


def group_key(summary: dict) -> str:
    obstacle = summary["pedestrian"] if summary["obstacle"] == "pedestrian" else "none"
    parts = [
        f"v{summary['speed']:g}",
        summary["weather"],
        obstacle,
    ]
    # The detector arm decides the outcome, so it belongs in the key. Without it
    # an oracle run and a model run of the same cell collapse into one group and
    # the "model"'s contacts are computed from the oracle's runs.
    parts.append(summary.get("detector", "?"))
    if summary.get("model"):
        parts.append(Path(str(summary["model"])).parent.parent.name)
    policy = summary.get("policy", "ttc")
    if policy != "envelope":
        parts.append(policy)
    if summary["fault"] != "none":
        parts.append(summary["fault"])
        if summary.get("miss_seconds") is not None:
            parts.append(f"miss={summary['miss_seconds']:g}s")
    if summary["traffic_profile"] != "none":
        parts.append(f"traffic={summary['traffic_profile']}")
    return " | ".join(parts)


def aggregate(summaries: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    failed: dict[str, int] = {}
    for summary in summaries:
        key = group_key(summary)
        if summary.get("error"):
            # A crashed run is not an incident-free run. Counting it as a run
            # with collisions=0 is how a campaign of failures looks like a
            # campaign of successes.
            failed[key] = failed.get(key, 0) + 1
            continue
        groups.setdefault(key, []).append(summary)

    result = {}
    for key in sorted(set(groups) | set(failed)):
        runs = groups.get(key, [])
        total = len(runs)
        if total == 0:
            result[key] = {"runs": 0, "failed": failed.get(key, 0), "valid": False}
            continue
        collisions = sum(1 for run in runs if run.get("collisions", 0) > 0)
        contacts = sum(1 for run in runs if run.get("pedestrian_contacts", 0) > 0)
        hold_bad = sum(1 for run in runs if run.get("hold_violations", 0) > 0)
        reached = sum(1 for run in runs if run.get("speed_reached", True))
        stopped = sum(1 for run in runs if run.get("stopped"))
        false_stops = sum(1 for run in runs if run.get("false_stop"))
        misses = sum(1 for run in runs if run.get("miss"))
        gaps = [run.get("stopped_bumper_gap_m") or run.get("stopped_gap_m")
                for run in runs
                if run.get("stopped_bumper_gap_m") is not None
                or run.get("stopped_gap_m") is not None]
        bumper_min = [run.get("min_bumper_gap_m") for run in runs
                      if run.get("min_bumper_gap_m") is not None]
        ttcs = [run.get("min_ttc_s") for run in runs if run.get("min_ttc_s") is not None]

        result[key] = {
            "runs": total,
            "failed": failed.get(key, 0),
            # A cell where the ego never drove the requested speed measured
            # something else; the table must say so instead of averaging it in.
            "speed_reached_rate": round(reached / total, 3),
            "collisions": collisions,
            "collision_rate": round(collisions / total, 3),
            "pedestrian_contacts": contacts,
            "pedestrian_contact_ci95": [round(value, 3)
                                        for value in wilson_interval(contacts, total)],
            "hold_violations": hold_bad,
            "speed_reached_runs": reached,
            "collision_ci95": [round(value, 3) for value in wilson_interval(collisions, total)],
            "stopped": stopped,
            "stopped_rate": round(stopped / total, 3),
            "stopped_ci95": [round(value, 3) for value in wilson_interval(stopped, total)],
            "false_stops": false_stops,
            "false_stop_rate": round(false_stops / total, 3),
            "misses": misses,
            "miss_rate": round(misses / total, 3),
            "mean_stopped_gap_m": round(sum(gaps) / len(gaps), 2) if gaps else None,
            # A true median: sorted(x)[n // 2] is the upper middle value for
            # an even n and overstated the gaps the report quoted.
            "median_bumper_gap_m": (round(statistics.median(bumper_min), 2)
                                    if bumper_min else None),
            "mean_min_ttc_s": round(sum(ttcs) / len(ttcs), 3) if ttcs else None,
            "mean_distance_m": round(sum(run["distance_m"] for run in runs) / total, 1),
        }
    return result


def markdown(aggregate_result: dict, scenarios: int) -> str:
    lines = [
        "# Closed-loop batch",
        "",
        f"Runs: **{scenarios}**. Proportions are per scenario group, with 95% Wilson intervals.",
        "",
        "| Scenario | Runs | Failed | Stopped | Contacts | Collision | Hold viol. | Speed reached | Stop gap to bumper (m) | min bumper gap (m) | min TTC (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, block in aggregate_result.items():
        if block.get("runs", 0) == 0:
            lines.append(
                f"| {key} | 0 | {block.get('failed', 0)} | — | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {key} | {block['runs']} | {block.get('failed', 0)} | "
            f"{block['stopped']} ({block['stopped_rate']:.2f}) | "
            f"{block['pedestrian_contacts']} | "
            f"{block['collisions']} ({block['collision_rate']:.2f}) | "
            f"{block['hold_violations']} | {block['speed_reached_runs']} | "
            f"{block['mean_stopped_gap_m']} | {block['median_bumper_gap_m']} | "
            f"{block['mean_min_ttc_s']} |"
        )
    lines += [
        "",
        "## How to read this",
        "",
        "- `Stopped` means the ego held < 0.1 m/s for 0.25 s after moving.",
        "- `Contacts` counts collisions with the pedestrian itself. `Collision`",
        "  counts every collision sensor event, scenery included, so the two differ.",
        "- `Stop gap to bumper` is the gap a grader would measure, not the",
        "  centre-to-centre distance: contact happens at a centre gap of ~2.7 m.",
        "- `Hold viol.` counts runs where the ego moved more than 0.3 m after the stop.",
        "- `Speed reached` counts runs where the ego reached 95% of the speed it was",
        "  allowed to drive; a run that never got there measured something else.",
        "- `False stop` comes from the no-obstacle control runs only.",
        "- `Miss` means an obstacle was present, the ego never braked, and it hit",
        "  the obstacle or passed within 2 m of it.",
        "- These are counts over a few dozen runs, not crash rates per million km.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch closed-loop scenarios")
    parser.add_argument("--detector", choices=("oracle", "model"), default="oracle")
    parser.add_argument("--model", default=None)
    parser.add_argument("--speeds", default="5,10,15")
    parser.add_argument("--weathers", default="ClearNoon,HardRain,DenseFog")
    parser.add_argument("--pedestrians", default="standing,crossing")
    parser.add_argument("--faults", default="none")
    parser.add_argument("--fault-at", type=float, default=2.0)
    parser.add_argument("--brake-scale", type=float, default=0.3)
    parser.add_argument("--miss-seconds", type=float, default=0.5)
    parser.add_argument("--fault-gap", type=float, default=None)
    parser.add_argument("--traffic-profile",
                        choices=("none", "cautious", "normal", "aggressive", "mixed"),
                        default="none")
    parser.add_argument("--traffic-count", type=int, default=0)
    parser.add_argument("--distance", type=float, default=25.0)
    parser.add_argument("--imgsz", type=int, default=640,
                        help="detector inference resolution (640 or 1280)")
    parser.add_argument("--confidence", type=float, default=0.45,
                        help="detector confidence threshold")
    parser.add_argument("--detector-device", default=None,
                        help="GPU for the detector, e.g. cuda:1")
    parser.add_argument("--map", default="Town01")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--control-seconds", type=float, default=10.0,
                        help="Duration of no-obstacle control runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1,
                        help="run each cell this many times with different seeds")
    parser.add_argument("--policy", choices=("envelope", "proportional", "ttc"), default="envelope")
    # Must be a value closed_loop.Scenario actually honours. It used to default
    # to "auto", which run_scenario never matches, so every batch and campaign
    # run silently started from rest 25 m out — the defect that invalidated the
    # first 108-run table. Keep this list identical to closed_loop.parse_args.
    parser.add_argument("--runup", choices=("initial", "off"), default="initial")
    parser.add_argument("--stop-after-pass", action="store_true", default=False,
                        help="end the run when the pedestrian is behind the ego")
    parser.add_argument("--corridor", type=float, default=1.4,
                        help="lateral half-width of the driving corridor, m")
    parser.add_argument("--stepout-entry-ttc", type=float, default=None)
    parser.add_argument("--no-occluder", action="store_true", default=False)
    parser.add_argument("--latency-ms", type=float, default=0.0,
                        help="delay every control command by this many ms")
    parser.add_argument("--corridor-prediction", action="store_true", default=False,
                        help="enable the predicted-entry corridor in the braking policy")
    parser.add_argument("--stand-seconds", type=float, default=2.0,
                        help="sudden_stand: seconds the walker holds inside the corridor")
    parser.add_argument("--pedestrian-blueprint", default=None)
    parser.add_argument("--range-source", choices=("mono", "truth", "stereo", "stereo_cam"),
                        default="mono")
    parser.add_argument("--stereo-baseline", type=float, default=0.5)
    parser.add_argument("--speed-bias", type=float, default=0.0)
    parser.add_argument("--speed-noise", type=float, default=0.0)
    parser.add_argument("--occluder-blueprint", default=None)
    parser.add_argument("--occluder-offset", type=float, default=4.0)
    parser.add_argument("--save-first-object-frame", action="store_true", default=False)
    parser.add_argument("--trigger-distance", type=float, default=18.0,
                        help="range at which a crossing walker starts moving; "
                             "must scale with speed or it leaves the lane early")
    parser.add_argument("--tire-friction", type=float, default=None,
                        help="override the weather's tire_friction")
    parser.add_argument("--ego-autopilot", action="store_true", default=False,
                        help="EXPERIMENTAL: Traffic Manager drives, policy only brakes")
    parser.add_argument("--visibility", type=float, default=None)
    parser.add_argument("--control", action="store_true",
                        help="Add no-obstacle runs to measure false stops")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    scenarios = build_grid(args)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else run_dir(f"batch_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)

    summaries: list[dict] = []
    for index, scenario in enumerate(scenarios, start=1):
        print(f"[{index}/{len(scenarios)}] {scenario.slug}")
        # Not `run_dir`: that name is the imported per-user path helper above.
        scenario_dir = out_dir / f"{index:03d}_{scenario.slug}"
        try:
            summaries.append(run_scenario(client, scenario, scenario_dir))
        except Exception as error:  # noqa: BLE001
            print(f"  failed: {error}")
            # A run whose summary exists is a completed run: keep it and mark
            # the failure afterwards. Only a run without a summary is excluded,
            # otherwise every contact (where the log used to raise) disappears
            # from the aggregate.
            summary_path = scenario_dir / "summary.json"
            if summary_path.exists():
                record = json.loads(summary_path.read_text())
                record["post_run_error"] = f"{type(error).__name__}: {error}"
            else:
                record = dict(scenario.__dict__)
                record["error"] = f"{type(error).__name__}: {error}"
            summaries.append(record)

    aggregate_result = aggregate(summaries)

    fields = [
        "group", "runs", "failed", "collisions", "collision_rate", "collision_ci95",
        "stopped", "stopped_rate", "stopped_ci95", "false_stops",
        "false_stop_rate", "misses", "miss_rate", "mean_stopped_gap_m",
        "mean_min_ttc_s", "mean_distance_m", "speed_reached_rate",
    ]
    with (out_dir / "aggregate.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, block in aggregate_result.items():
            writer.writerow({
                "group": key,
                **{field: block.get(field) for field in fields if field != "group"},
            })

    (out_dir / "aggregate.json").write_text(json.dumps(aggregate_result, indent=2))
    (out_dir / "runs.json").write_text(json.dumps(summaries, indent=2))
    (out_dir / "report.md").write_text(markdown(aggregate_result, len(scenarios)))

    print(markdown(aggregate_result, len(scenarios)))
    print(f"output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
