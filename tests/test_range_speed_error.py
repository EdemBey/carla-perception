"""Unit tests for --range-source and --speed-bias/--speed-noise (no simulator)."""

from __future__ import annotations

import inspect
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import closed_loop  # noqa: E402
from closed_loop import (Scenario, parse_args, policy_range, policy_speed,  # noqa: E402
                         stereo_disparity, stereo_range, subpixel_peak)
from control.braking import BrakingConfig, BrakingController  # noqa: E402
from perception.distance import MonocularDistance  # noqa: E402
from perception.types import Box  # noqa: E402


def test_defaults_keep_current_behaviour() -> None:
    for scenario in (Scenario(), parse_args([])):
        assert scenario.range_source == "mono"
        assert scenario.stereo_baseline_m == 0.5
        assert scenario.speed_bias == 0.0
        assert scenario.speed_noise_mps == 0.0
        assert scenario.occluder_blueprint is None
    parsed = parse_args(["--range-source", "stereo", "--stereo-baseline", "0.12",
                         "--speed-bias", "-0.1", "--speed-noise", "0.5",
                         "--occluder-blueprint", "vehicle.lincoln.mkz_2020"])
    assert (parsed.range_source, parsed.stereo_baseline_m) == ("stereo", 0.12)
    assert (parsed.speed_bias, parsed.speed_noise_mps) == (-0.1, 0.5)
    assert parsed.occluder_blueprint == "vehicle.lincoln.mkz_2020"


def test_mono_keeps_the_estimate_and_draws_nothing() -> None:
    rng = random.Random(1)
    state = rng.getstate()
    assert policy_range("mono", 12.0, 0.5, 0.5, rng) is None
    assert rng.getstate() == state


def test_truth_returns_the_supplied_range() -> None:
    assert policy_range("truth", 12.3, -0.4, 0.5, random.Random(0)) == (12.3, -0.4)


def _stereo_sigma(range_m: float, baseline_m: float, seed: int = 3) -> float:
    rng = random.Random(seed)
    return statistics.pstdev(policy_range("stereo", range_m, 1.0, baseline_m, rng)[0]
                             for _ in range(20000))


def test_stereo_sigma_scales_with_range_squared() -> None:
    near, far = _stereo_sigma(10.0, 0.5), _stereo_sigma(30.0, 0.5)
    assert abs(near - 100 * 0.25 / (640 * 0.5)) / near < 0.03   # 0.078 m
    assert abs(far - 900 * 0.25 / (640 * 0.5)) / far < 0.03     # 0.703 m
    assert 8.5 < far / near < 9.5
    # A shorter baseline is proportionally worse.
    assert abs(_stereo_sigma(30.0, 0.12) / far - 0.5 / 0.12) < 0.2


def test_stereo_is_reproducible_per_seed_and_moves_lateral_with_range() -> None:
    draws = [[policy_range("stereo", 20.0, 2.0, 0.5, random.Random(seed))
              for _ in range(3)] for seed in (5, 5, 6)]
    assert draws[0] == draws[1]
    assert draws[0] != draws[2]
    noisy, lateral = draws[0][0]
    assert abs(lateral - 2.0 * noisy / 20.0) < 1e-12


def test_speed_defaults_are_identity_and_bias_is_multiplicative() -> None:
    rng = random.Random(0)
    state = rng.getstate()
    assert policy_speed(8.33, 0.0, 0.0, rng) == 8.33
    assert rng.getstate() == state
    assert abs(policy_speed(10.0, 0.1, 0.0, rng) - 11.0) < 1e-12
    assert abs(policy_speed(10.0, -0.1, 0.0, rng) - 9.0) < 1e-12


def test_speed_noise_sigma_and_seed() -> None:
    rng = random.Random(42)
    samples = [policy_speed(13.9, 0.0, 0.5, rng) for _ in range(20000)]
    assert abs(statistics.mean(samples) - 13.9) < 0.02
    assert abs(statistics.pstdev(samples) - 0.5) < 0.015
    again = random.Random(42)
    assert [policy_speed(13.9, 0.0, 0.5, again) for _ in range(5)] == samples[:5]


def test_speed_error_reaches_only_the_policy_call() -> None:
    """Run-up, triggers and logging keep the true speed: the perturbed speed
    appears once, as the controller's input."""
    source = inspect.getsource(closed_loop.run_scenario)
    assert source.count("policy_speed(") == 1
    call = source[source.index("controller.update("):]
    assert call.index("policy_speed(") < call.index(")\n")


def test_controller_uses_supplied_range_and_keeps_mono_otherwise() -> None:
    controller = BrakingController(MonocularDistance.from_fov(1280, 90.0),
                                   BrakingConfig(policy="envelope", max_speed_mps=10.0))
    # 1.70 m pedestrian, 60 px tall: the height prior says 18.1 m.
    box = Box(610.0, 300.0, 670.0, 360.0, 0.9, 0)
    mono = controller._corridor_distance([box], 5.0, 0.0)
    assert abs(mono - 640 * 1.70 / 60) < 1e-6
    controller.reset()
    controller._ranges = {box: (7.5, 0.2)}
    assert controller._corridor_distance([box], 5.0, 0.0) == 7.5
    # Outside the corridor by the supplied lateral: not a threat.
    controller.reset()
    controller._ranges = {box: (7.5, 3.0)}
    assert controller._corridor_distance([box], 5.0, 0.0) is None
    # Through update(): the override reaches the logged distance.
    controller.reset()
    command = controller.update([box], speed_mps=5.0, now_ms=0.0,
                                ranges={box: (7.5, 0.2)})
    assert command.distance_m == 7.5


def test_stereo_cam_is_parsed() -> None:
    parsed = parse_args(["--range-source", "stereo_cam", "--stereo-baseline", "0.12"])
    assert (parsed.range_source, parsed.stereo_baseline_m) == ("stereo_cam", 0.12)


def test_subpixel_peak_finds_the_parabola_vertex() -> None:
    assert subpixel_peak(0.5, 1.0, 0.5) == 0.0
    # y = 1 - (x - 0.3)^2 sampled at -1, 0, 1.
    values = [1.0 - (x - 0.3) ** 2 for x in (-1.0, 0.0, 1.0)]
    assert abs(subpixel_peak(*values) - 0.3) < 1e-12
    assert subpixel_peak(1.0, 1.0, 1.0) == 0.0   # flat: no refinement


def _project(forward: float, lateral: float, below: float, pitch_deg: float = 15.0,
             f: float = 640.0) -> tuple[float, float, float]:
    """Camera-frame (Z, row, col) of an ego-frame point, camera pitched down."""
    p = math.radians(pitch_deg)
    z = forward * math.cos(p) + below * math.sin(p)
    y = -forward * math.sin(p) + below * math.cos(p)
    return z, 360.0 + f * y / z, 640.0 + f * lateral / z


def test_stereo_range_undoes_the_pitch() -> None:
    for forward, lateral, below in ((20.0, 1.0, 1.5), (8.0, -0.6, 1.4), (35.0, 2.5, 1.6)):
        z, row, col = _project(forward, lateral, below)
        got = stereo_range(640.0 * 0.5 / z, row, col, 0.5)
        assert abs(got[0] - forward) < 1e-9 and abs(got[1] - lateral) < 1e-9
    # Z along the tilted axis is not the forward range: at 8 m, 1.4 m below the camera, it is 1.1% long.
    z, row, col = _project(8.0, 0.0, 1.4)
    assert abs(stereo_range(640.0 * 0.5 / z, row, col, 0.5, pitch_deg=0.0)[0]
               - 8.0) / 8.0 > 0.01


def _texture(seed: int = 0) -> np.ndarray:
    image = np.random.default_rng(seed).uniform(0, 255, (720, 1280)).astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), 2.0)


def test_disparity_recovers_a_synthetic_shift() -> None:
    left = _texture()
    box = Box(600.0, 300.0, 660.0, 420.0, 0.9, 0)
    for shift in (17.0, 12.4, 3.7):
        # right(u) = left(u + shift): the scene moves left in the right camera.
        warp = np.float32([[1, 0, shift], [0, 1, 0]])
        right = cv2.warpAffine(left, warp, (1280, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        got = stereo_disparity(left.astype(np.uint8), right.astype(np.uint8), box, 0.5)
        assert got is not None and abs(got - shift) < 0.15, (shift, got)


def test_disparity_rejects_outside_window_flat_and_uncorrelated() -> None:
    left = _texture()
    box = Box(600.0, 300.0, 660.0, 420.0, 0.9, 0)
    right = np.roll(left, -200, axis=1)   # 200 px > f B / 2 m = 160 px
    assert stereo_disparity(left.astype(np.uint8), right.astype(np.uint8), box, 0.5) is None
    flat = np.full((720, 1280), 128, np.uint8)
    assert stereo_disparity(flat, flat, box, 0.5) is None
    other = _texture(seed=1).astype(np.uint8)
    assert stereo_disparity(left.astype(np.uint8), other, box, 0.5) is None
