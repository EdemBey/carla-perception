"""Tests for the continuous proportional braking policy."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from control.braking import (  # noqa: E402
    STATE_EMERGENCY,
    STATE_HOLD,
    BrakingConfig,
    BrakingController,
)
from perception.distance import MonocularDistance  # noqa: E402
from test_braking import (  # noqa: E402
    CAMERA_H,
    CAMERA_PITCH,
    CAMERA_TO_BUMPER,
    IMAGE_H,
    REACTION_S,
    projected_box,
    run_approach,
)


def proportional_controller(v0: float) -> BrakingController:
    distance = MonocularDistance.from_fov(
        1280, 90.0, image_height_px=IMAGE_H, camera_height_m=CAMERA_H,
        camera_pitch_deg=CAMERA_PITCH)
    config = BrakingConfig(
        policy="proportional", max_speed_mps=v0,
        camera_to_bumper_m=CAMERA_TO_BUMPER, standoff_m=4.0,
        reaction_time_s=REACTION_S)
    return BrakingController(distance, config)


def test_brake_rises_with_distance_and_is_rate_limited() -> None:
    controller = proportional_controller(10.0)
    first = controller.update([projected_box(20.0)], 10.0, 0.0)
    second = controller.update([projected_box(16.0)], 10.0, 50.0)
    assert 0.0 <= first.brake <= 1.0
    assert second.brake > first.brake
    # 4.0/s over a 50 ms tick is 0.2, and the emergency branch must not fire
    # here: 10 m/s with 9 m of braking room needs 5.6 m/s^2.
    assert second.brake <= first.brake + 0.2 + 1e-9


def test_proportional_emergency_only_when_physically_late() -> None:
    controller = proportional_controller(10.0)
    command = controller.update([projected_box(5.0)], 10.0, 0.0)
    assert command.brake == 1.0
    assert command.state == STATE_EMERGENCY


def test_proportional_stops_without_contact_from_ten_metres_per_second() -> None:
    min_gap = run_approach("proportional", 10.0, 30.0)
    assert min_gap > 3.5


def test_proportional_stops_from_fifty_km_h() -> None:
    min_gap = run_approach("proportional", 13.9, 60.0, ticks=2000)
    assert min_gap > 3.5


def test_proportional_hold_label_agrees_with_the_summary_standstill() -> None:
    """Rolling at 0.3 m/s under the hold brake is not yet a standstill."""
    controller = proportional_controller(5.0)
    command = controller.update([projected_box(4.8)], 0.3, 0.0)
    assert command.brake == 1.0
    assert command.state == STATE_EMERGENCY
    assert command.reason.startswith("hold:")
    command = controller.update([projected_box(4.8)], 0.0, 50.0)
    assert command.state == STATE_HOLD
