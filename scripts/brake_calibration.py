#!/usr/bin/env python
"""brake_calibration.py - measure what a brake command actually does.

Why this exists
---------------
control/braking.py turns a required deceleration into a brake command with

    brake = required_decel / max_decel_mps2

and assumes max_decel_mps2 = 8.0. Neither the linearity of that mapping nor the
value 8.0 has ever been verified in the simulator. Both sit in the safety path:
at 5 m/s the policy never escalates because its own requirement falls as the
vehicle slows, and the command stays near 0.15. Whether that command delivers
the deceleration the formula assumes is exactly what this measures.

Method
------
No detector, no pedestrian, no annotation. The ego is held at a target speed on
the straightest available spawn point, then given a fixed brake command with
zero throttle. Speed is logged every tick until it stops or the budget expires.
Deceleration is the least-squares slope of speed against time, skipping the
first two samples because brake pressure takes a moment to build.

Usage (through the job wrapper, which starts the server):
    ./bin/carla job brake_calibration
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import carla  # noqa: E402

from carla_utils.paths import run_dir  # noqa: E402

DT = 0.05
SETTLE_TICKS = 6
MAX_TICKS = 400          # 20 s at 20 Hz


def speed_of(actor: carla.Actor) -> float:
    velocity = actor.get_velocity()
    return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)


def fit_deceleration(times: list[float], speeds: list[float]) -> float | None:
    """Least-squares slope of speed against time, returned as a deceleration."""
    if len(times) < 3:
        return None
    n = len(times)
    mean_t = sum(times) / n
    mean_v = sum(speeds) / n
    numerator = sum((t - mean_t) * (v - mean_v) for t, v in zip(times, speeds))
    denominator = sum((t - mean_t) ** 2 for t in times)
    if denominator == 0:
        return None
    return -numerator / denominator      # speed falls, so the slope is negative


def straight_spawn_point(world: carla.World) -> carla.Transform:
    """The straightest spawn point, so steering plays no part in the measurement."""
    best = None
    best_curvature = float("inf")
    for candidate in world.get_map().get_spawn_points():
        waypoint = world.get_map().get_waypoint(candidate.location)
        if waypoint is None:
            continue
        following = waypoint.next(8.0)
        if not following:
            continue
        delta = abs(following[0].transform.rotation.yaw
                    - waypoint.transform.rotation.yaw)
        curvature = min(delta, 360.0 - delta)
        if curvature < best_curvature:
            best_curvature = curvature
            best = candidate
    if best is None:
        raise RuntimeError("no spawn point found")
    return best


def run_trial(world: carla.World, ego: carla.Actor, spawn: carla.Transform,
              target_speed: float, command: float) -> dict:
    # Accelerate with throttle instead of setting the velocity directly.
    # `set_target_velocity` writes the velocity field, and the physics engine
    # then collapses it on the next tick, which made every brake command look
    # identical in an earlier version of this experiment.
    ego.set_transform(carla.Transform(spawn.location + carla.Location(z=0.3),
                                      spawn.rotation))
    ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    world.tick()

    for _ in range(600):
        ego.apply_control(carla.VehicleControl(throttle=1.0, brake=0.0,
                                               hand_brake=False, steer=0.0))
        world.tick()
        if speed_of(ego) >= target_speed:
            break

    start_speed = speed_of(ego)
    times: list[float] = []
    speeds: list[float] = [start_speed]
    travelled = 0.0
    previous = start_speed

    for tick in range(MAX_TICKS):
        ego.apply_control(carla.VehicleControl(throttle=0.0, brake=command,
                                               hand_brake=False, steer=0.0))
        world.tick()
        current = speed_of(ego)
        travelled += (previous + current) / 2.0 * DT
        previous = current
        times.append((tick + 1) * DT)
        speeds.append(current)
        if current < 0.1:
            break

    deceleration = fit_deceleration(times[2:], speeds[2:])
    return {
        "target_speed_mps": target_speed,
        "command": command,
        "initial_speed_mps": round(start_speed, 3),
        "deceleration_mps2": None if deceleration is None else round(deceleration, 3),
        "stopping_distance_m": round(travelled, 2),
        "stopping_time_s": round(times[-1], 2) if times else 0.0,
        "final_speed_mps": round(speeds[-1], 3),
        "stopped": speeds[-1] < 0.1,
    }


def summarise(rows: list[dict]) -> list[dict]:
    """Median per (target speed, command) across repetitions."""
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["target_speed_mps"], row["command"]), []).append(row)

    summary = []
    for (speed, command), group in sorted(grouped.items()):
        decels = [r["deceleration_mps2"] for r in group
                  if r["deceleration_mps2"] is not None]
        summary.append({
            "target_speed_mps": speed,
            "command": command,
            "repetitions": len(group),
            "median_deceleration_mps2": (
                round(statistics.median(decels), 3) if decels else None),
            "median_stopping_distance_m": round(
                statistics.median([r["stopping_distance_m"] for r in group]), 2),
            "median_stopping_time_s": round(
                statistics.median([r["stopping_time_s"] for r in group]), 2),
            "stopped_share": round(
                sum(1 for r in group if r["stopped"]) / len(group), 2),
        })
    return summary


def build_report(summary: list[dict], assumed_max_decel: float = 8.0) -> str:
    lines = ["# Brake calibration", "",
             "Measured deceleration against the brake command, per initial speed.",
             "",
             "| initial speed (m/s) | command | reps | median decel (m/s^2) | "
             "decel / command | median stopping distance (m) | stopped |",
             "|---|---|---|---|---|---|---|"]
    for row in summary:
        decel = row["median_deceleration_mps2"]
        ratio = ("n/a" if not decel or row["command"] == 0
                 else f"{decel / row['command']:.2f}")
        lines.append(
            f"| {row['target_speed_mps']:g} | {row['command']:g} | "
            f"{row['repetitions']} | {decel} | {ratio} | "
            f"{row['median_stopping_distance_m']} | {row['stopped_share']} |")
    lines.append("")
    lines.append(
        f"`decel / command` is the implied maximum deceleration if the brake "
        f"were linear. The policy assumes {assumed_max_decel:g} m/s^2, so a "
        "column well below that means the policy under-brakes at low commands.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure brake command to deceleration")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--speeds", default="5,10,15")
    parser.add_argument("--commands", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args(argv)

    speeds = [float(value) for value in args.speeds.split(",")]
    commands = [float(value) for value in args.commands.split(",")]

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    world.apply_settings(settings)

    library = world.get_blueprint_library()
    blueprint = library.filter("vehicle.tesla.model3")[0]
    spawn = straight_spawn_point(world)
    ego = world.try_spawn_actor(blueprint, spawn)
    if ego is None:
        raise SystemExit("could not spawn the ego vehicle")

    rows: list[dict] = []
    try:
        for speed in speeds:
            for command in commands:
                for _ in range(args.repetitions):
                    row = run_trial(world, ego, spawn, speed, command)
                    rows.append(row)
                    print(f"  v={speed:g} brake={command:g} -> "
                          f"{row['deceleration_mps2']} m/s2, "
                          f"{row['stopping_distance_m']} m, "
                          f"stopped={row['stopped']}", file=sys.stderr)
    finally:
        ego.destroy()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)

    out_dir = run_dir("brake")
    with (out_dir / "trials.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarise(rows)
    (out_dir / "calibration.json").write_text(json.dumps(summary, indent=2))
    report = build_report(summary)
    (out_dir / "report.md").write_text(report)
    print(report)
    print(f"written to {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
