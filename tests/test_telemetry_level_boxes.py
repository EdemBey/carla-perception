"""Telemetry must not look up actors for level geometry (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.annotation_extractor import BBox2D  # noqa: E402
from carla_utils.telemetry import TelemetryWriter  # noqa: E402


class _Ego:
    def get_transform(self):
        return carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation())

    def get_control(self):
        return carla.VehicleControl()

    def get_angular_velocity(self):
        return carla.Vector3D()

    def get_velocity(self):
        return carla.Vector3D()

    def get_acceleration(self):
        return carla.Vector3D()

    def get_location(self):
        return carla.Location()


class _World:
    def get_actor(self, actor_id):
        if actor_id < 0:
            raise OverflowError("can't convert negative value to unsigned int")
        return None


def test_parked_vehicle_box_does_not_reach_get_actor(tmp_path: Path) -> None:
    """Regression: actor_id -2 for parked cars crashed every pilot episode."""
    writer = TelemetryWriter(tmp_path)
    writer.start_episode(1, "Town03", "ClearNoon", 2.0)
    parked = BBox2D(10.0, 10.0, 60.0, 40.0, 2, -2)

    writer.write_frame(1, 0, 0.0, _Ego(), [parked], _World())
    writer.end_episode()

    rows = next(tmp_path.rglob("objects_ep001.csv")).read_text().splitlines()
    assert len(rows) == 1     # header only
