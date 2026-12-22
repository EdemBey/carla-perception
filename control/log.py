"""Decision logging for the control loop.

Every braking decision is written to CSV so a run can be replayed and audited
afterwards: what the camera saw, what the controller decided, and why. The same
log format is used in the simulator and on the robot, which makes the
sim-to-real comparison a diff of two files instead of a manual review.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .braking import Command

FIELDS = [
    "wall_time_s", "sim_time_s", "state", "throttle", "brake", "steer",
    "distance_m", "ttc_s", "num_objects", "reason", "target_speed_mps",
    # Closed loop only, on ticks where a detection matches the walker: its
    # monocular range, the true camera-frame range, and estimate / truth.
    "walker_est_m", "walker_true_m", "walker_ratio",
]


class DecisionLogger:
    """Appends control decisions to a CSV file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=FIELDS)
        self._writer.writeheader()

    def log(self, command: Command, wall_time_s: float,
            sim_time_s: float | None = None, num_objects: int = 0,
            walker_est_m: float | None = None,
            walker_true_m: float | None = None) -> None:
        ratio = (walker_est_m / walker_true_m
                 if walker_est_m is not None and walker_true_m else None)
        self._writer.writerow({
            "wall_time_s": f"{wall_time_s:.4f}",
            "sim_time_s": "" if sim_time_s is None else f"{sim_time_s:.3f}",
            "state": command.state,
            "throttle": f"{command.throttle:.3f}",
            "brake": f"{command.brake:.3f}",
            "steer": f"{command.steer:.3f}",
            "distance_m": "" if command.distance_m is None else f"{command.distance_m:.2f}",
            "ttc_s": "" if command.ttc_s is None else f"{command.ttc_s:.3f}",
            "num_objects": num_objects,
            "reason": command.reason,
            "target_speed_mps": (
                "" if command.target_speed_mps is None
                else f"{command.target_speed_mps:.2f}"),
            "walker_est_m": "" if walker_est_m is None else f"{walker_est_m:.2f}",
            "walker_true_m": "" if walker_true_m is None else f"{walker_true_m:.2f}",
            "walker_ratio": "" if ratio is None else f"{ratio:.3f}",
        })

    def close(self) -> None:
        try:
            self._handle.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "DecisionLogger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
