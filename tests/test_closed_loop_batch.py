"""Unit tests for the closed-loop batch grid (no simulator)."""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import closed_loop_batch as batch  # noqa: E402


def _args(**overrides) -> argparse.Namespace:
    base = dict(
        detector="oracle", model=None,
        speeds="5,10", weathers="ClearNoon,HardRain", pedestrians="standing,crossing",
        faults="none", fault_at=2.0, brake_scale=0.3,
        miss_seconds=0.5, fault_gap=None,
        traffic_profile="none", traffic_count=0,
        distance=25.0, map="Town01", max_seconds=30.0, control_seconds=10.0,
        seed=42, control=False, out=None,
        policy="envelope", runup="initial", visibility=None, repeats=1,
        stop_after_pass=False, trigger_distance=18.0, imgsz=640,
        corridor=1.4, detector_device=None,
        confidence=0.45,
        tire_friction=None,
        ego_autopilot=False,
        stepout_entry_ttc=None,
        stand_seconds=2.0,
        no_occluder=False,
        corridor_prediction=False,
        latency_ms=0.0,
        pedestrian_blueprint=None,
        save_first_object_frame=False,
        range_source="mono", stereo_baseline=0.5,
        speed_bias=0.0, speed_noise=0.0,
        occluder_blueprint=None, occluder_offset=4.0,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_grid_is_the_cross_product() -> None:
    scenarios = batch.build_grid(_args())

    assert len(scenarios) == 2 * 2 * 2      # speeds x weathers x pedestrians
    assert {scenario.speed for scenario in scenarios} == {5.0, 10.0}
    assert {scenario.weather for scenario in scenarios} == {"ClearNoon", "HardRain"}


def test_control_runs_are_added_per_speed_and_weather() -> None:
    scenarios = batch.build_grid(_args(control=True))

    no_obstacle = [s for s in scenarios if s.obstacle == "none"]
    assert len(no_obstacle) == 2 * 2        # speeds x weathers, not per pedestrian


def test_seed_reaches_every_scenario() -> None:
    scenarios = batch.build_grid(_args(seed=7))

    assert all(scenario.seed == 7 for scenario in scenarios)


def test_batch_runup_values_are_ones_the_scenario_honours() -> None:
    """Regression: the batch defaulted to "auto", which the single-run
    scenario never matches, so every campaign cell silently started from rest."""
    import closed_loop

    source = inspect.getsource(batch.main)
    assert 'choices=("initial", "off")' in source
    assert 'default="initial"' in source
    assert 'scenario.runup == "initial"' in inspect.getsource(closed_loop.run_scenario)


def test_group_key_separates_detector_arms() -> None:
    oracle = {"pedestrian": "standing", "obstacle": "pedestrian", "speed": 5.0,
              "weather": "ClearNoon", "policy": "envelope", "detector": "oracle",
              "fault": "none", "traffic_profile": "none"}
    model = dict(oracle, detector="model", model="runs/u/train/m/weights/best.pt")

    assert batch.group_key(oracle) != batch.group_key(model)


def test_failed_run_is_not_counted_as_an_incident_free_run() -> None:
    good = {"pedestrian": "standing", "obstacle": "pedestrian", "speed": 5.0,
            "weather": "ClearNoon", "policy": "envelope", "detector": "oracle",
            "fault": "none", "traffic_profile": "none", "stopped": True,
            "false_stop": False, "miss": False, "collisions": 0,
            "pedestrian_contacts": 0, "stopped_gap_m": 9.0,
            "min_bumper_gap_m": 6.0, "min_ttc_s": 2.0, "distance_m": 20.0,
            "stopped_bumper_gap_m": 6.0, "speed_reached": True,
            "hold_violations": 0}
    failed = dict(good, error="TimeoutException: no response")

    result = batch.aggregate([good, failed])
    block = next(iter(result.values()))
    assert block["runs"] == 1
    assert block["failed"] == 1


def test_a_group_that_only_failed_is_not_reported_as_zero_contacts() -> None:
    failed = {"pedestrian": "standing", "obstacle": "pedestrian", "speed": 5.0,
              "weather": "ClearNoon", "policy": "envelope", "detector": "oracle",
              "fault": "none", "traffic_profile": "none",
              "error": "TimeoutException"}

    block = next(iter(batch.aggregate([failed]).values()))
    assert block["runs"] == 0
    assert block["failed"] == 1
    assert "pedestrian_contacts" not in block


def test_main_does_not_shadow_the_run_dir_helper() -> None:
    """Regression: `run_dir = ...` inside main() shadowed the imported helper.

    That raised UnboundLocalError before the first scenario, so the batch runner
    never worked at all. The name must stay reserved for the helper.
    """
    source = inspect.getsource(batch.main)

    assert "run_dir = " not in source
    assert callable(batch.run_dir)


def test_median_bumper_gap_is_a_true_median() -> None:
    """Regression: sorted(x)[n // 2] reported the upper middle value."""
    base = {"pedestrian": "standing", "obstacle": "pedestrian", "speed": 5.0,
            "weather": "ClearNoon", "policy": "envelope", "detector": "oracle",
            "fault": "none", "traffic_profile": "none", "stopped": True,
            "false_stop": False, "miss": False, "collisions": 0,
            "pedestrian_contacts": 0, "stopped_gap_m": 9.0, "min_ttc_s": 2.0,
            "distance_m": 20.0, "speed_reached": True, "hold_violations": 0}
    runs = [dict(base, min_bumper_gap_m=gap, stopped_bumper_gap_m=gap)
            for gap in (1.0, 2.0, 3.0, 10.0)]

    block = next(iter(batch.aggregate(runs).values()))
    assert block["median_bumper_gap_m"] == 2.5


def test_stepout_is_a_grid_pedestrian() -> None:
    scenarios = batch.build_grid(_args(pedestrians="stepout", speeds="8", weathers="ClearNoon"))

    assert [scenario.pedestrian for scenario in scenarios] == ["stepout"]
