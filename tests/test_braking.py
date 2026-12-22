"""Unit tests for the braking policy (no simulator, no robot)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from control.braking import (  # noqa: E402
    STATE_CAUTION,
    STATE_EMERGENCY,
    STATE_HOLD,
    STATE_NORMAL,
    STATE_STOPPED,
    BrakingConfig,
    BrakingController,
)
from perception.distance import MonocularDistance  # noqa: E402
from perception.types import Box  # noqa: E402

FOCAL = 640.0  # 1280 px at 90 degrees horizontal FoV
PEDESTRIAN_HEIGHT = 1.70


def box_at_distance(distance_m: float, class_id: int = 0,
                    confidence: float = 0.9) -> Box:
    """Builds a box whose height corresponds to the given distance."""
    height = FOCAL * PEDESTRIAN_HEIGHT / distance_m
    return Box(x1=600.0, y1=300.0, x2=660.0, y2=300.0 + height,
               confidence=confidence, class_id=class_id)


def make_controller(**overrides) -> BrakingController:
    config = BrakingConfig(**overrides)
    distance = MonocularDistance.from_fov(1280, 90.0)
    return BrakingController(distance, config)


def test_clear_road_cruises() -> None:
    controller = make_controller()
    command = controller.update([], speed_mps=2.0, now_ms=0.0)
    assert command.state == STATE_NORMAL
    assert command.brake == 0.0
    assert command.throttle > 0.0


def test_close_obstacle_triggers_emergency() -> None:
    controller = make_controller()
    command = controller.update([box_at_distance(4.0)], speed_mps=5.0, now_ms=0.0)
    assert command.state == STATE_EMERGENCY
    assert command.brake == 1.0
    assert command.ttc_s is not None and command.ttc_s < 1.5


def test_medium_distance_cautions() -> None:
    controller = make_controller()
    command = controller.update([box_at_distance(10.0)], speed_mps=5.0, now_ms=0.0)
    assert command.state == STATE_CAUTION
    assert 0.0 < command.brake <= 1.0


def test_far_obstacle_is_ignored_at_low_speed() -> None:
    controller = make_controller()
    command = controller.update([box_at_distance(40.0)], speed_mps=2.0, now_ms=0.0)
    assert command.state == STATE_NORMAL


def test_stopping_distance_beats_ttc() -> None:
    """At 15 m/s a 50 m obstacle still needs full braking."""
    controller = make_controller(max_speed_mps=20.0)
    command = controller.update([box_at_distance(50.0)], speed_mps=15.0, now_ms=0.0)
    assert command.state == STATE_EMERGENCY
    assert command.brake == 1.0


def test_watchdog_stops_when_frames_stop() -> None:
    controller = make_controller(watchdog_ms=200.0)
    controller.update([], speed_mps=2.0, now_ms=0.0, frame_time_ms=0.0)
    command = controller.update([], speed_mps=2.0, now_ms=500.0, frame_time_ms=0.0)
    assert command.state == STATE_EMERGENCY
    assert command.brake == 1.0
    assert "watchdog" in command.reason


def test_watchdog_recovers_after_a_fresh_frame() -> None:
    controller = make_controller(watchdog_ms=200.0)
    controller.update([], speed_mps=2.0, now_ms=0.0, frame_time_ms=0.0)
    controller.update([], speed_mps=2.0, now_ms=500.0, frame_time_ms=0.0)  # trip
    command = controller.update([], speed_mps=2.0, now_ms=600.0, frame_time_ms=600.0)
    assert command.state == STATE_NORMAL


def test_emergency_stop_overrides_everything() -> None:
    controller = make_controller()
    command = controller.update([], speed_mps=2.0, now_ms=0.0, emergency_stop=True)
    assert command.state == STATE_STOPPED
    assert command.brake == 1.0


def test_low_confidence_is_ignored() -> None:
    controller = make_controller(min_confidence=0.45)
    command = controller.update([box_at_distance(4.0, confidence=0.2)],
                                speed_mps=5.0, now_ms=0.0)
    assert command.state == STATE_NORMAL


def test_unknown_class_is_ignored() -> None:
    controller = make_controller()
    command = controller.update([box_at_distance(4.0, class_id=99)],
                                speed_mps=5.0, now_ms=0.0)
    assert command.state == STATE_NORMAL


def test_closest_object_wins() -> None:
    controller = make_controller()
    command = controller.update(
        [box_at_distance(30.0), box_at_distance(4.0)],
        speed_mps=5.0, now_ms=0.0,
    )
    assert command.state == STATE_EMERGENCY
    assert command.distance_m is not None and command.distance_m < 5.0


def test_reset_clears_watchdog() -> None:
    controller = make_controller(watchdog_ms=200.0)
    controller.update([], speed_mps=2.0, now_ms=0.0)
    controller.update([], speed_mps=2.0, now_ms=500.0)
    controller.reset()
    command = controller.update([], speed_mps=2.0, now_ms=10_000.0)
    assert command.state == STATE_NORMAL


# ── Envelope policy ─────────────────────────────────────────────────────────

IMAGE_H = 720
CY = IMAGE_H / 2.0
CAMERA_H = 2.4
CAMERA_PITCH = 15.0   # the closed-loop camera looks 15 degrees down
CAMERA_TO_BUMPER = 0.9
DT = 0.05
REACTION_S = 0.21
THROTTLE_ACCEL = 3.0


def _row(drop_m: float, camera_range_m: float) -> float:
    """Image row of a point ``drop_m`` below the camera at that range."""
    angle = math.atan(drop_m / camera_range_m) - math.radians(CAMERA_PITCH)
    return CY + FOCAL * math.tan(angle)


def projected_box(camera_range_m: float, height_m: float = 1.70) -> Box:
    """A pedestrian box projected exactly as the camera sees it.

    Below ``blind_zone_m`` the feet leave the image and the box is clipped at
    the bottom row, which is what makes the height-based estimate grow as the
    object gets nearer.
    """
    head_row = _row(CAMERA_H - height_m, camera_range_m)
    feet_row = _row(CAMERA_H, camera_range_m)
    return Box(x1=620.0, y1=head_row, x2=680.0, y2=min(feet_row, IMAGE_H),
               confidence=0.9, class_id=0)


def envelope_controller(v0: float) -> BrakingController:
    distance = MonocularDistance.from_fov(1280, 90.0, image_height_px=IMAGE_H,
                                          camera_height_m=CAMERA_H,
                                          camera_pitch_deg=CAMERA_PITCH)
    config = BrakingConfig(policy="envelope", max_speed_mps=v0,
                           camera_to_bumper_m=CAMERA_TO_BUMPER, standoff_m=4.0,
                           reaction_time_s=REACTION_S)
    return BrakingController(distance, config)


def run_approach(policy: str, v0: float, bumper_gap0: float,
                 ticks: int = 1200, record: list | None = None) -> float:
    """One-dimensional approach: returns the smallest bumper gap seen.

    The command reaches the wheels after the reaction time and the brakes
    follow the measured curve (fitted to the 10 m/s calibration row). Only the
    throttle path adds speed, capped at the policy's target: the earlier
    version let ``target_speed_mps`` set the speed directly during the lag,
    which teleported the car to the comfort envelope instead of making it
    brake into it. ``record`` receives (speed, gap, state, applied_brake).
    """
    distance = MonocularDistance.from_fov(1280, 90.0, image_height_px=IMAGE_H,
                                          camera_height_m=CAMERA_H,
                                          camera_pitch_deg=CAMERA_PITCH)
    config = BrakingConfig(policy=policy, max_speed_mps=v0,
                           camera_to_bumper_m=CAMERA_TO_BUMPER, standoff_m=4.0,
                           reaction_time_s=REACTION_S)
    controller = BrakingController(distance, config)

    speed = v0
    gap = bumper_gap0
    delay = [0.0] * int(round(REACTION_S / DT))
    min_gap = gap
    now_ms = 0.0

    for _ in range(ticks):
        if gap <= 0.0:
            break
        command = controller.update([projected_box(gap + CAMERA_TO_BUMPER)],
                                    speed_mps=speed, now_ms=now_ms)
        delay.append(command.brake)
        applied = delay.pop(0)
        if applied < 0.05:
            # Normal/caution with no brake yet: throttle only, and only up to
            # the speed the policy allows. The target must never set the speed
            # directly: that teleported the car down to the comfort envelope
            # inside the reaction lag.
            target = command.target_speed_mps
            if target is None:
                target = v0
            if speed < target:
                speed = min(speed + THROTTLE_ACCEL * DT, target)
        else:
            decel = min(8.4, 2.0 + 6.3 * applied)
            speed = max(0.0, speed - decel * DT)
        gap -= speed * DT
        min_gap = min(min_gap, gap)
        now_ms += DT * 1000.0
        if record is not None:
            record.append((speed, gap, command.state, applied))

    return min_gap


def test_speed_envelope_is_monotone_and_finite() -> None:
    from control.braking import speed_envelope

    assert speed_envelope(0.0, 2.0, 0.21) == 0.0
    assert speed_envelope(0.0, 6.0, 0.21) == 0.0
    values = [speed_envelope(room, 2.0, 0.21) for room in (1, 2, 5, 10, 20, 50)]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_envelope_uses_shortest_room() -> None:
    controller = envelope_controller(v0=8.0)
    command = controller.update([box_at_distance(30.0)], speed_mps=6.0,
                                now_ms=0.0, visibility_m=12.0)
    assert command.state == STATE_CAUTION
    assert command.target_speed_mps is not None and command.target_speed_mps <= 5.0


def test_envelope_truncated_box_brakes() -> None:
    controller = envelope_controller(v0=5.0)
    command = controller.update([projected_box(2.0)], speed_mps=4.0, now_ms=0.0)
    assert command.state == STATE_EMERGENCY
    assert command.brake == 1.0


def box_at_side(distance_m: float, lateral_m: float) -> Box:
    """A pedestrian box at a known range and lateral offset."""
    height = FOCAL * PEDESTRIAN_HEIGHT / distance_m
    centre_x = 1280.0 / 2.0 + lateral_m * FOCAL / distance_m
    return Box(x1=centre_x - height / 4.0, y1=300.0,
               x2=centre_x + height / 4.0, y2=300.0 + height,
               confidence=0.9, class_id=0)


def test_envelope_ignores_sidewalk() -> None:
    controller = envelope_controller(v0=5.0)
    command = controller.update([box_at_side(10.0, lateral_m=5.0)],
                                speed_mps=5.0, now_ms=0.0)
    assert command.state == STATE_NORMAL


def test_envelope_holds_after_stopping() -> None:
    controller = envelope_controller(v0=5.0)
    stopping = projected_box(4.8)
    controller.update([stopping], speed_mps=0.0, now_ms=0.0)
    for tick in range(1, 40):
        command = controller.update([stopping], speed_mps=0.0,
                                    now_ms=tick * DT * 1000.0)
        assert command.state == STATE_HOLD
        assert command.brake == 1.0


def test_old_policy_crawls_into_the_pedestrian() -> None:
    """Regression: the TTC policy has no standoff, so 5 m/s ends in contact."""
    assert run_approach("ttc", v0=5.0, bumper_gap0=12.0) <= 0.0


def test_envelope_stops_with_clearance() -> None:
    gap = run_approach("envelope", v0=5.0, bumper_gap0=12.0)
    assert gap >= 3.0


def test_envelope_stops_with_clearance_from_far() -> None:
    """The pedestrian first seen at 60 m must not change the stop point."""
    gap = run_approach("envelope", v0=10.0, bumper_gap0=60.0)
    assert 3.0 <= gap <= 5.0


def test_one_tick_never_changes_speed_more_than_the_brakes_can() -> None:
    """The 1-D model must obey the brake curve it claims to follow.

    Earlier the envelope arm set speed to ``target_speed_mps`` directly during
    the reaction lag, producing 100+ m/s^2 one-tick decelerations and stopping
    the car against an obstacle it could not physically have avoided.
    """
    for v0 in (5.0, 10.0, 15.0):
        record: list = []
        gap = run_approach("envelope", v0=v0, bumper_gap0=60.0, record=record)
        assert gap > 0.0
        for (v_before, _, _, _), (v_after, _, _, _) in zip(record, record[1:]):
            assert (v_before - v_after) / DT <= 8.4 + 1e-6


# ── Hold state against missed detections ────────────────────────────────────

def test_one_missed_frame_does_not_release_the_hold() -> None:
    """The defect this pins: a stopped car with a pedestrian 0.9 m from the
    bumper got ``normal, throttle 0.4`` after a single frame without a box."""
    controller = envelope_controller(v0=5.0)
    stopping = projected_box(4.8)
    for tick in range(5):
        command = controller.update([stopping], speed_mps=0.0,
                                    now_ms=tick * DT * 1000.0)
    assert command.state == STATE_HOLD

    command = controller.update([], speed_mps=0.0, now_ms=5 * DT * 1000.0)
    assert command.state == STATE_HOLD
    assert command.brake == 1.0
    assert command.throttle == 0.0


def test_hold_label_agrees_with_the_summary_standstill() -> None:
    """Rolling at 0.4 m/s the brake still holds, but the state must not say
    ``hold`` while the closed-loop summary does not yet call the car stopped."""
    controller = envelope_controller(v0=5.0)
    command = controller.update([projected_box(4.8)], speed_mps=0.4, now_ms=0.0)
    assert command.brake == 1.0
    assert command.state == STATE_EMERGENCY
    command = controller.update([projected_box(4.8)], speed_mps=0.0,
                                now_ms=DT * 1000.0)
    assert command.state == STATE_HOLD


def test_hold_survives_a_burst_of_missed_frames() -> None:
    controller = envelope_controller(v0=5.0)
    stopping = projected_box(4.8)
    now = 0.0
    for _ in range(5):
        controller.update([stopping], speed_mps=0.0, now_ms=now)
        now += DT * 1000.0
    # 0.8 s of darkness, shorter than hold_release_s: still holding.
    for _ in range(int(0.8 / DT)):
        command = controller.update([], speed_mps=0.0, now_ms=now)
        assert command.state == STATE_HOLD, f"released after {now:.2f} ms"
        now += DT * 1000.0


def test_hold_releases_after_the_corridor_stays_clear() -> None:
    controller = envelope_controller(v0=5.0)
    stopping = projected_box(4.8)
    now = 0.0
    controller.update([stopping], speed_mps=0.0, now_ms=now)
    now += DT * 1000.0
    command = controller.update([], speed_mps=0.0, now_ms=now)
    assert command.state == STATE_HOLD
    # hold_release_s = 1.0 s: release only after the corridor is clear longer.
    command = None
    for _ in range(int(1.6 / DT)):
        now += DT * 1000.0
        command = controller.update([], speed_mps=0.0, now_ms=now)
    assert command is not None and command.state == STATE_NORMAL
    assert not controller._latched_emergency


def test_hold_survives_a_missed_frame_in_fog() -> None:
    """With a visibility limit the hold used to release to ``normal`` on the
    first missed detection, which is the weather where misses are most likely."""
    controller = envelope_controller(v0=5.0)
    stopping = projected_box(4.8)
    for tick in range(5):
        command = controller.update([stopping], speed_mps=0.0,
                                    now_ms=tick * DT * 1000.0, visibility_m=15.0)
    assert command.state == STATE_HOLD

    command = controller.update([], speed_mps=0.0, now_ms=5 * DT * 1000.0,
                                visibility_m=15.0)
    assert command.state == STATE_HOLD
    assert command.brake == 1.0


def test_fog_latch_releases_once_the_corridor_stays_clear() -> None:
    """The other half of the fog defect: the latch never dropped, so the car
    crawled at 0.37 m/s after the pedestrian had gone."""
    controller = envelope_controller(v0=5.0)
    stopping = projected_box(4.8)
    now = 0.0
    controller.update([stopping], speed_mps=0.0, now_ms=now, visibility_m=15.0)
    now += DT * 1000.0
    command = None
    for _ in range(int(2.0 / DT)):
        now += DT * 1000.0
        command = controller.update([], speed_mps=0.0, now_ms=now,
                                    visibility_m=15.0)
        if command.state == STATE_NORMAL:
            break
    assert command is not None and command.state == STATE_NORMAL
    # Released, but still not faster than the visibility envelope allows.
    assert command.target_speed_mps is not None
    assert command.target_speed_mps <= 6.0



def box_at_lateral(distance_m: float, lateral_m: float,
                   class_id: int = 0) -> Box:
    """A pedestrian box displaced sideways by ``lateral_m`` at ``distance_m``."""
    height = FOCAL * PEDESTRIAN_HEIGHT / distance_m
    centre = 640.0 + FOCAL * lateral_m / distance_m
    return Box(x1=centre - 30.0, y1=300.0, x2=centre + 30.0,
               y2=300.0 + height, confidence=0.9, class_id=class_id)


def test_corridor_covers_the_swept_path() -> None:
    """The ego is 1.08 m half-wide and a pedestrian about 0.3 m half-wide, so a
    centre at 1.3 m is still in the path; the old 1.2 m corridor missed it."""
    wide = make_controller(policy="envelope")
    command = wide.update([box_at_lateral(10.0, 1.3)], speed_mps=5.0, now_ms=0.0)
    assert command.state != STATE_NORMAL

    narrow = make_controller(policy="envelope", corridor_half_width_m=1.2)
    command = narrow.update([box_at_lateral(10.0, 1.3)], speed_mps=5.0, now_ms=0.0)
    assert command.state == STATE_NORMAL


def test_emergency_latch_survives_a_lost_object() -> None:
    """A latched emergency brake must not return to throttle on a dark frame.

    At 50 km/h the detector lost the pedestrian after the emergency latch, the
    policy answered ``clear road`` and the car drove on into it.
    """
    for policy in ("envelope", "proportional"):
        controller = make_controller(policy=policy, max_speed_mps=20.0)
        first = controller.update([box_at_distance(12.0)], speed_mps=13.9,
                                  now_ms=0.0)
        assert first.state == STATE_EMERGENCY, policy
        lost = controller.update([], speed_mps=10.0, now_ms=100.0)
        assert lost.state == STATE_EMERGENCY, policy
        assert lost.brake == 1.0, policy


# ── Lost detection at point-blank range ─────────────────────────────────────

def _stop_then_lose(bumper_gap_m: float) -> BrakingController:
    controller = envelope_controller(v0=13.9)
    for tick in range(5):
        controller.update([projected_box(bumper_gap_m + CAMERA_TO_BUMPER)],
                          speed_mps=0.0, now_ms=tick * DT * 1000.0)
    return controller


def _tick_dark(controller: BrakingController, seconds: float):
    now = 5 * DT * 1000.0
    command = None
    for _ in range(int(seconds / DT)):
        command = controller.update([], speed_mps=0.0, now_ms=now)
        now += DT * 1000.0
    return command


def test_point_blank_loss_never_releases() -> None:
    """HardRain 013: stopped 0.1 m from the pedestrian, the feet left the frame,
    and after hold_release_s the car got ``clear road`` and drove into it."""
    command = _tick_dark(_stop_then_lose(0.05), 3.0)
    assert command.state != STATE_NORMAL
    assert command.brake == 1.0
    assert command.throttle == 0.0


def test_loss_at_normal_hold_gap_still_releases() -> None:
    command = _tick_dark(_stop_then_lose(4.3), 3.0)
    assert command.state == STATE_NORMAL
    assert command.brake == 0.0


def test_latched_emergency_blocks_clear_road() -> None:
    controller = envelope_controller(v0=10.0)
    command = controller.update([projected_box(10.0)], speed_mps=10.0, now_ms=0.0)
    assert command.state == STATE_EMERGENCY
    command = controller.update([], speed_mps=0.0, now_ms=300.0)
    assert command.state != STATE_NORMAL
    assert command.brake == 1.0


def test_far_obstacle_clears_latch_after_stopping() -> None:
    """A transient close false positive must not cause a 0.25 m/s ratchet crawl
    once the ego slows below 0.5 m/s and sees the real walker far ahead."""
    for policy in ("envelope", "proportional"):
        controller = make_controller(policy=policy, max_speed_mps=8.33)
        # Transient false positive at 8.1 m latches emergency braking.
        first = controller.update([box_at_distance(8.1)], speed_mps=8.0, now_ms=0.0)
        assert first.state == STATE_EMERGENCY, policy
        assert controller._latched_emergency, policy

        # Ego brakes below 0.5 m/s; false positive is gone and real walker is 45 m away.
        # Proportional ramps brake down over 0.25 s, so allow two 0.2 s steps.
        now = 1000.0
        resumed = controller.update([box_at_distance(45.0)], speed_mps=0.3, now_ms=now)
        assert not controller._latched_emergency, policy
        if policy == "proportional":
            now += 200.0
            resumed = controller.update([box_at_distance(45.0)], speed_mps=0.3, now_ms=now)
        assert resumed.state == STATE_NORMAL, policy
        assert resumed.throttle > 0.0, policy

        # As speed rises past 0.5 m/s, it must keep cruising instead of re-latching.
        cruising = controller.update([box_at_distance(44.9)], speed_mps=0.6, now_ms=now + 100.0)
        assert cruising.state == STATE_NORMAL, policy
        assert cruising.brake == 0.0, policy
