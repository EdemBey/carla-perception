"""Telemetry: per-frame kinematics written next to the images.

The dataset alone answers "what does the camera see". Kinematic analysis needs
"how the vehicle moved while seeing it": speed, acceleration, control inputs,
and for every annotated object its distance and world position.

Output per episode (inside ``<dataset>/telemetry``):

  ego_ep001.csv      one row per saved frame: ego state and control
  objects_ep001.csv  one row per annotated object per frame
  meta_ep001.json    map, weather, friction, frame and object counts

CSV is used on purpose: pandas reads it directly and no extra dependency is
needed inside the CARLA container.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import carla

EGO_FIELDS = [
    "episode", "frame_id", "sim_time", "map", "weather", "friction",
    "x", "y", "z", "yaw", "speed_mps", "accel_mps2", "angular_speed",
    "throttle", "brake", "steer", "num_objects",
]

OBJECT_FIELDS = [
    "episode", "frame_id", "sim_time", "actor_id", "type_id", "class_id",
    "distance_m", "world_x", "world_y", "world_z",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_area",
]


def _speed(actor: carla.Actor) -> float:
    velocity = actor.get_velocity()
    return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)


def _accel(actor: carla.Actor) -> float:
    acceleration = actor.get_acceleration()
    return math.sqrt(acceleration.x ** 2 + acceleration.y ** 2 + acceleration.z ** 2)


class TelemetryWriter:
    """Writes ego and object telemetry, one pair of CSV files per episode."""

    def __init__(self, dataset_dir: str | Path) -> None:
        self.directory = Path(dataset_dir) / "telemetry"
        self.directory.mkdir(parents=True, exist_ok=True)
        self._ego_file = None
        self._ego_writer = None
        self._objects_file = None
        self._objects_writer = None
        self._episode = None
        self._meta: dict = {}

    def start_episode(self, episode: int, map_name: str, weather: str,
                      friction: float) -> None:
        self.end_episode()

        self._episode = episode
        stem = f"ep{episode:03d}"

        self._ego_file = (self.directory / f"ego_{stem}.csv").open("x", newline="")
        self._ego_writer = csv.DictWriter(self._ego_file, fieldnames=EGO_FIELDS)
        self._ego_writer.writeheader()

        self._objects_file = (self.directory / f"objects_{stem}.csv").open("x", newline="")
        self._objects_writer = csv.DictWriter(self._objects_file, fieldnames=OBJECT_FIELDS)
        self._objects_writer.writeheader()

        self._meta = {
            "episode": episode,
            "map": map_name,
            "weather": weather,
            "friction": friction,
            "frames": 0,
            "objects": 0,
        }

    def write_frame(self, episode: int, frame_id: int, sim_time: float,
                    ego: carla.Actor, bboxes, world: carla.World) -> None:
        if self._ego_writer is None:
            return

        transform = ego.get_transform()
        control = ego.get_control()
        angular = ego.get_angular_velocity()

        self._ego_writer.writerow({
            "episode": episode,
            "frame_id": frame_id,
            "sim_time": f"{sim_time:.3f}",
            "map": self._meta.get("map", ""),
            "weather": self._meta.get("weather", ""),
            "friction": self._meta.get("friction", ""),
            "x": f"{transform.location.x:.3f}",
            "y": f"{transform.location.y:.3f}",
            "z": f"{transform.location.z:.3f}",
            "yaw": f"{transform.rotation.yaw:.2f}",
            "speed_mps": f"{_speed(ego):.3f}",
            "accel_mps2": f"{_accel(ego):.3f}",
            "angular_speed": f"{math.sqrt(angular.x ** 2 + angular.y ** 2 + angular.z ** 2):.3f}",
            "throttle": f"{control.throttle:.3f}",
            "brake": f"{control.brake:.3f}",
            "steer": f"{control.steer:.3f}",
            "num_objects": len(bboxes),
        })
        self._meta["frames"] += 1

        ego_location = ego.get_location()
        for bbox in bboxes:
            # Level geometry (parked vehicles, signs) has no actor, and a
            # negative id does not convert to an unsigned CARLA actor id.
            if bbox.actor_id < 0:
                continue
            actor = world.get_actor(bbox.actor_id)
            if actor is None:
                continue
            location = actor.get_location()
            self._objects_writer.writerow({
                "episode": episode,
                "frame_id": frame_id,
                "sim_time": f"{sim_time:.3f}",
                "actor_id": bbox.actor_id,
                "type_id": actor.type_id,
                "class_id": bbox.class_id,
                "distance_m": f"{ego_location.distance(location):.3f}",
                "world_x": f"{location.x:.3f}",
                "world_y": f"{location.y:.3f}",
                "world_z": f"{location.z:.3f}",
                "bbox_x1": f"{bbox.x_min:.1f}",
                "bbox_y1": f"{bbox.y_min:.1f}",
                "bbox_x2": f"{bbox.x_max:.1f}",
                "bbox_y2": f"{bbox.y_max:.1f}",
                "bbox_area": f"{bbox.area:.1f}",
            })
            self._meta["objects"] += 1

    def end_episode(self) -> None:
        if self._ego_file is None:
            return
        for handle in (self._ego_file, self._objects_file):
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass
        if self._episode is not None:
            meta_path = self.directory / f"meta_ep{self._episode:03d}.json"
            meta_path.write_text(json.dumps(self._meta, indent=2))
        self._ego_file = None
        self._ego_writer = None
        self._objects_file = None
        self._objects_writer = None
        self._episode = None
