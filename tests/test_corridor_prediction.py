"""Tests for the predictive lateral corridor (BrakingConfig.corridor_prediction)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from control.braking import (  # noqa: E402
    STATE_EMERGENCY,
    STATE_NORMAL,
    predicted_in_corridor,
)
from perception.types import Box  # noqa: E402
from test_braking import FOCAL, PEDESTRIAN_HEIGHT, make_controller  # noqa: E402

HALF_WIDTH = 1.4
SPEED = 8.33
DT = 0.05


def test_walking_in_is_a_threat() -> None:
    assert predicted_in_corridor(12.0, 3.0, -1.4, SPEED, HALF_WIDTH)


def test_walking_out_is_not_a_threat() -> None:
    assert not predicted_in_corridor(12.0, 3.0, 1.4, SPEED, HALF_WIDTH)


def test_standing_off_the_lane_is_not_a_threat() -> None:
    assert not predicted_in_corridor(12.0, 3.0, 0.0, SPEED, HALF_WIDTH)


def test_standing_in_the_lane_is_a_threat() -> None:
    assert predicted_in_corridor(12.0, 0.5, 0.0, SPEED, HALF_WIDTH)


def test_entry_window_gates_a_far_entry() -> None:
    assert predicted_in_corridor(55.0, 15.4, -1.4, 5.0, HALF_WIDTH)
    assert not predicted_in_corridor(55.0, 15.4, -1.4, 5.0, HALF_WIDTH, 0.5, 3.0)


def bearing_box(range_m: float, bearing: float) -> Box:
    """A pedestrian box whose height reads ``range_m`` and centre ``bearing``."""
    height = FOCAL * PEDESTRIAN_HEIGHT / range_m
    centre = 640.0 + FOCAL * bearing
    return Box(x1=centre - 30.0, y1=300.0, x2=centre + 30.0,
               y2=300.0 + height, confidence=0.9, class_id=0)


def scenario(frames: int, start_m: float, lateral, speed=None,
             range_scale=None, rng: random.Random | None = None,
             bearing_sigma: float = 0.003, range_sigma: float = 0.05):
    """``(now_ms, box, speed)`` per 50 ms frame.

    ``lateral(i)`` is the true offset, ``speed(i)`` the ego speed and
    ``range_scale(i)`` a range bias; with ``rng`` the bearing and range get
    Gaussian noise.
    """
    speed = speed or (lambda i: SPEED)
    range_scale = range_scale or (lambda i: 1.0)
    out, distance = [], start_m
    for i in range(frames):
        y = lateral(i)
        bearing, scale = y / distance, range_scale(i)
        if rng is not None:
            bearing += rng.gauss(0.0, bearing_sigma)
            scale *= 1.0 + rng.gauss(0.0, range_sigma)
        out.append((i * 50.0, bearing_box(distance * scale, bearing), speed(i)))
        distance -= speed(i) * DT
    return out


def threats(frames, flag: bool = True, policy: str = "envelope"):
    """Per frame: whether the off-corridor object was a predicted threat."""
    controller = make_controller(policy=policy, corridor_prediction=flag)
    out = []
    for now, box, v in frames:
        controller.update([box], v, now)
        out.append(controller._predicted_threat)
    return out


def commands(frames, **overrides):
    controller = make_controller(policy="envelope", **overrides)
    return [controller.update([box], v, now) for now, box, v in frames]


def static(frames: int, start_m: float, **kwargs):
    return scenario(frames, start_m, lambda i: 3.0, **kwargs)


def walker(rng: random.Random | None):
    return scenario(12, 20.0, lambda i: 3.0 - 1.4 * i * DT, rng=rng)


# frames at 20 Hz for 40 -> 10 m and 25 -> 8 m at 8.33 m/s
CASES = {
    "static": static(73, 40.0),
    "range_bias": static(40, 20.0, range_scale=lambda i: 1.2 - 0.4 * i / 39),
    "noisy_static": static(41, 25.0, rng=random.Random(0)),
    "walker": walker(random.Random(0)),
    "decelerating": static(80, 25.0, speed=lambda i: max(1.0, SPEED - 2.0 * i * DT)),
    "jump": scenario(20, 20.0, lambda i: 2.5 if i == 12 else 3.0),
    "walk_then_stand": scenario(40, 30.0, lambda i: max(3.0, 4.5 - 1.4 * i * DT)),
    "five_samples": scenario(5, 15.0, lambda i: 3.0 - 1.4 * i * DT),
}


def test_static_never_a_threat() -> None:
    assert not any(threats(CASES["static"]))


def test_range_bias_is_not_motion() -> None:
    assert not any(threats(CASES["range_bias"]))


def test_noisy_static_never_a_threat() -> None:
    for seed in range(200):
        assert not any(threats(static(41, 25.0, rng=random.Random(seed)))), seed


def test_noisy_walker_found_within_seven_frames() -> None:
    """Within 7 frames of the first possible prediction (frame 6 of 12)."""
    found = sum(any(threats(walker(random.Random(seed)))) for seed in range(200))
    assert found >= 198, found


def test_decelerating_ego_static_never_a_threat() -> None:
    assert not any(threats(CASES["decelerating"]))


def test_one_inward_jump_is_not_a_threat() -> None:
    assert not any(threats(CASES["jump"]))


def test_walker_who_stops_clears_within_ten_frames() -> None:
    flags = threats(CASES["walk_then_stand"])
    assert any(flags)
    stopped = 22  # 4.5 -> 3.0 m at 1.4 m/s takes 1.07 s
    assert not any(flags[stopped + 10:]), flags


def test_five_samples_are_not_evidence() -> None:
    assert not any(threats(CASES["five_samples"]))


def test_predicted_threat_brakes_with_the_comfort_curve() -> None:
    for policy in ("envelope", "proportional"):
        controller = make_controller(policy=policy, corridor_prediction=True)
        states = [controller.update([box], v, now).state
                  for now, box, v in walker(None)]
        assert states[0] == STATE_NORMAL
        assert STATE_EMERGENCY not in states, (policy, states)


def test_flag_off_ignores_off_corridor_objects() -> None:
    """Off, every case gives the same commands as an empty road, as before."""
    for name, frames in CASES.items():
        off = commands(frames)
        empty = make_controller(policy="envelope")
        assert off == [empty.update([], v, now) for now, _, v in frames], name
