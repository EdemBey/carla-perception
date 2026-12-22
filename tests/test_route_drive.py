"""Unit tests for the route drive's red-light violation rule (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import route_drive as rd  # noqa: E402


def test_crossing_the_own_stop_line_on_red_is_a_violation() -> None:
    assert rd.ran_red_light((1.2, 7), None, True, 2.0)
    assert rd.ran_red_light((1.2, 7), 9, True, 2.0)         # next line took its place


def test_no_violation_on_green_far_standing_or_before_the_line() -> None:
    assert not rd.ran_red_light((1.2, 7), None, False, 8.0)  # crossed on green
    assert not rd.ran_red_light((12.0, 7), None, True, 8.0)  # line left the lane far ahead
    assert not rd.ran_red_light((1.2, 7), None, True, 0.0)   # standing
    assert not rd.ran_red_light((1.2, 7), 7, True, 2.0)      # still before the line
    assert not rd.ran_red_light(None, 7, True, 8.0)


def test_stop_line_is_the_nearest_one_ahead_in_the_own_lane() -> None:
    import carla

    class Light:
        def __init__(self, state: str) -> None:
            self.state = state

        def get_state(self) -> str:
            return self.state

    ego = carla.Transform(carla.Location(0, 0, 0), carla.Rotation(yaw=0))
    near, far = Light("red"), Light("green")
    lines = [(far, carla.Location(30, 0, 0)), (near, carla.Location(12, 0.5, 0)),
             (Light("x"), carla.Location(5, 4.0, 0)),      # other lane
             (Light("y"), carla.Location(-3, 0, 0))]       # behind

    distance, light, state = rd.nearest_stop_line(ego, lines)

    assert light is near and state == "red" and abs(distance - 12) < 1e-6


def test_a_creeping_car_at_a_red_holds_though_the_curve_asks_for_no_brake() -> None:
    # The defect this guards: at 1.5 m/s the brake curve returns 0, the speed
    # controller took over and the car crept through the light at 1-2 m/s.
    brake, hold = rd.light_command(24.0, 1.5, 1.0)
    assert brake < 0.05
    assert hold


def test_far_from_the_line_nothing_is_commanded() -> None:
    assert rd.light_command(60.0, 13.5, 1.0) == (0.0, False)
    assert rd.light_command(40.0, 13.5, 1.0)[1] is False


def test_at_the_line_the_car_is_held_on_full_brake() -> None:
    assert rd.light_command(0.3, 0.0, 1.0) == (1.0, True)
    assert rd.light_command(0.5, 0.2, 1.0) == (1.0, True)  # room clamps to 0.5
    assert rd.light_command(0.3, 13.5, 1.0) == (1.0, True)  # 0.29 m at 50 km/h


def test_brake_grows_as_the_line_closes() -> None:
    values = [rd.light_command(d, 13.5, 1.0)[0] for d in (60.0, 40.0, 25.0, 15.0, 5.0)]
    assert values == sorted(values)
    assert values[-1] == 1.0


def test_a_green_light_asks_for_no_brake() -> None:
    import carla

    green = (12.0, None, carla.TrafficLightState.Green)
    assert rd.light_brake_distance(green, 13.5) is None
    red = (12.0, None, carla.TrafficLightState.Red)
    assert rd.light_brake_distance(red, 13.5) == 12.0
    assert rd.light_brake_distance(None, 13.5) is None


def test_a_walker_ahead_is_sent_across_the_ego_axis() -> None:
    import carla

    class Ego:
        def get_transform(self):
            return carla.Transform(carla.Location(0, 0, 0), carla.Rotation(yaw=0))

    # yaw 0: forward is +x, right is +y. A point 40 m ahead and 6 m to the
    # right must be walked to 8 m on the other side of the axis.
    destination = rd.walker_crossing(Ego(), carla.Location(40, 6, 0))
    assert destination is not None
    assert abs(destination.x - 40) < 1e-6
    assert abs(destination.y + 8) < 1e-6

    left = rd.walker_crossing(Ego(), carla.Location(40, -6, 0))
    assert left is not None and abs(left.y - 8) < 1e-6


def test_a_walker_too_close_far_or_off_the_road_is_rejected() -> None:
    import carla

    class Ego:
        def get_transform(self):
            return carla.Transform(carla.Location(0, 0, 0), carla.Rotation(yaw=0))

    ego = Ego()
    assert rd.walker_crossing(ego, carla.Location(10, 6, 0)) is None   # too close
    assert rd.walker_crossing(ego, carla.Location(80, 6, 0)) is None   # too far
    assert rd.walker_crossing(ego, carla.Location(-40, 6, 0)) is None  # behind
    assert rd.walker_crossing(ego, carla.Location(40, 12, 0)) is None  # off the road
