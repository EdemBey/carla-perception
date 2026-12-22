"""Unit tests for the closed-loop scenario bookkeeping (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from closed_loop import (  # noqa: E402
    Scenario,
    bumper_gap,
    classify,
    friction_for_weather,
    max_decel_over_window,
    walker_in_corridor,
)

from carla_utils.annotation_extractor import BBox2D  # noqa: E402
from perception.types import Box  # noqa: E402


def _summary(**overrides) -> dict:
    base = {
        "obstacle": "pedestrian",
        "false_stop": False,
        "collisions": 0,
        "miss": False,
        "stopped": True,
    }
    base.update(overrides)
    return base


def test_clear_control_run() -> None:
    assert classify(_summary(obstacle="none", stopped=False)) == "clear"


def test_false_stop_control_run() -> None:
    assert classify(_summary(obstacle="none", false_stop=True)) == "false_stop"


def test_collision_in_control_run() -> None:
    """No pedestrian, but the car hit scenery: that is not a clear run."""
    assert classify(_summary(obstacle="none", collisions=1)) == "collision"


def test_harness_corridor_follows_the_scenario() -> None:
    """The harness used a literal 1.2 m while the controller brakes on
    ``corridor_half_width_m`` (1.4 m), so a walker at 1.3 m was braked for
    but never recorded as in the corridor."""
    assert Scenario().corridor_half_width_m == 1.4
    assert walker_in_corridor(1.3, 10.0, 1.4)
    assert walker_in_corridor(-1.3, 10.0, 1.4)
    assert not walker_in_corridor(1.3, 10.0, 1.2)
    assert not walker_in_corridor(0.0, -1.0, 1.4)


def test_collision_wins_over_stopped() -> None:
    assert classify(_summary(collisions=1)) == "collision"


def test_miss() -> None:
    assert classify(_summary(stopped=False, miss=True)) == "miss"


def test_stopped() -> None:
    assert classify(_summary()) == "stopped"


def test_timeout() -> None:
    assert classify(_summary(stopped=False)) == "timeout"


def test_slug_is_readable_and_stable() -> None:
    scenario = Scenario(speed=15, distance=25, weather="HardRain",
                        pedestrian="change_direction", fault="camera_silent")
    assert scenario.slug == "oracle_v15_d25_HardRain_change_direction_camera_silent"


def test_no_obstacle_slug_marks_the_control_run() -> None:
    scenario = Scenario(obstacle="none")
    assert "no-obstacle" in scenario.slug


def test_bumper_gap_reaches_zero_at_contact() -> None:
    # Centre-to-centre contact happens at ~2.7 m, not at 0.
    assert abs(bumper_gap(2.7)) < 0.05


def test_scenario_defaults_use_the_envelope_policy_and_a_runup() -> None:
    scenario = Scenario()
    assert scenario.policy == "envelope"
    assert scenario.runup == "initial"
    assert scenario.hold_after_stop_s >= 3.0


def test_max_decel_over_a_window_ignores_a_single_tick_snap() -> None:
    """The per-tick metric reported 20-25 m/s^2: one tick of the standstill
    clamp, above what the measured brake curve delivers."""
    samples = [(0.0, 10.0), (0.1, 9.3), (0.2, 8.6), (0.3, 7.9),
               (0.4, 7.2), (0.5, 6.5), (0.6, 0.0)]
    windowed = max_decel_over_window(samples, 0.5)
    per_tick = max((a[1] - b[1]) / (b[0] - a[0]) for a, b in zip(samples, samples[1:]))
    assert windowed < 8.0
    assert per_tick > 20.0


def test_max_decel_over_a_window_needs_two_samples_far_enough_apart() -> None:
    assert max_decel_over_window([(0.0, 5.0)], 0.5) == 0.0
    assert max_decel_over_window([(0.0, 5.0), (0.1, 4.0)], 0.5) == 0.0


def test_tyre_friction_follows_the_weather_preset() -> None:
    """HardRain used to run with dry grip: the closed loop never applied the
    per-weather tyre friction the collection code already used."""
    assert friction_for_weather("HardRain") == 1.0
    assert friction_for_weather("DenseFog") == 1.6
    assert friction_for_weather("ClearNoon") == 2.0


def test_tyre_friction_can_be_overridden() -> None:
    assert friction_for_weather("HardRain", override=2.0) == 2.0


def _detection(x1: float, y1: float, x2: float, y2: float) -> Box:
    return Box(x1, y1, x2, y2, 0.9, 0)


def _pedestrian_box(x1: float, y1: float, x2: float, y2: float) -> BBox2D:
    return BBox2D(x1, y1, x2, y2, 0, 1234)


def test_detection_matches_the_pedestrian_on_overlap() -> None:
    from closed_loop import detection_matches

    assert detection_matches(
        _detection(100, 200, 140, 300), _pedestrian_box(98, 198, 142, 302))


def test_detection_matching_ignores_a_distant_object() -> None:
    from closed_loop import detection_matches

    assert not detection_matches(
        _detection(600, 100, 640, 200), _pedestrian_box(98, 198, 142, 302))


def test_detection_matching_rejects_a_box_that_swallows_the_pedestrian() -> None:
    from closed_loop import detection_matches

    assert not detection_matches(
        _detection(100, 200, 600, 500), _pedestrian_box(300, 300, 340, 400))


def test_detection_matching_accepts_a_small_box_inside_the_projection() -> None:
    from closed_loop import detection_matches

    assert detection_matches(
        _detection(310, 330, 330, 380), _pedestrian_box(300, 300, 340, 400))


def test_detection_matching_requires_the_same_class() -> None:
    from closed_loop import detection_matches

    car = Box(100, 200, 140, 300, 0.9, 2)
    assert not detection_matches(car, _pedestrian_box(98, 198, 142, 302))


def test_detection_matching_rejects_a_tiny_blob_inside_the_projection() -> None:
    from closed_loop import detection_matches

    assert not detection_matches(
        _detection(300, 300, 306, 310), _pedestrian_box(300, 300, 340, 400))


def test_object_matching_accepts_an_upright_misclassification() -> None:
    from closed_loop import detection_matches

    motorcycle = Box(100, 200, 140, 300, 0.7, 4)
    assert detection_matches(
        motorcycle, _pedestrian_box(98, 198, 142, 302), classes=(0, 1, 4))
    assert not detection_matches(
        motorcycle, _pedestrian_box(98, 198, 142, 302), classes=(0,))


def test_sudden_stand_steps_in_holds_two_seconds_then_leaves() -> None:
    import sys
    from pathlib import Path as _P

    sys.path.insert(0, str(_P(__file__).resolve().parent.parent / "scripts"))
    import closed_loop as loop

    assert loop.sudden_stand_behaviour(False, False, None) == "standing"
    assert loop.sudden_stand_behaviour(True, False, None) == "step_in"
    assert loop.sudden_stand_behaviour(True, True, None) == "standing"
    assert loop.sudden_stand_behaviour(True, True, 1.9) == "standing"
    assert loop.sudden_stand_behaviour(True, True, 2.0) == "retreat"
    # Once it has been inside, being outside again means it is leaving.
    assert loop.sudden_stand_behaviour(True, False, 2.1) == "retreat"


def test_the_walker_steps_towards_the_axis_from_either_side() -> None:
    import carla

    import sys
    from pathlib import Path as _P

    sys.path.insert(0, str(_P(__file__).resolve().parent.parent / "scripts"))
    import closed_loop as loop

    right = carla.Vector3D(0.0, 1.0, 0.0)
    # Walker on the +y side: towards the axis is -y, away is +y.
    assert loop.lane_step(right, 5.4).y == -1.0
    assert loop.lane_step(right, 5.4, away=True).y == 1.0
    # Walker on the -y side: the signs flip.
    assert loop.lane_step(right, -5.4).y == 1.0
    assert loop.lane_step(right, -5.4, away=True).y == -1.0
