"""Unit tests for the annotation occlusion depth and parked vehicles (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

import carla
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from carla_utils.annotation_projection import (  # noqa: E402
    BBox2D, ProjectionAnnotator, duplicates_box, parked_vehicle_labels)
import closed_loop as loop  # noqa: E402


class _Camera:
    """A camera at the origin looking along +x, as CARLA defines it."""

    def get_transform(self) -> carla.Transform:
        return carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation())


def _annotator() -> ProjectionAnnotator:
    return ProjectionAnnotator(world=None, width=1280, height=720, fov=90.0)


def test_near_depth_is_along_the_axis_not_the_range() -> None:
    # A corner 10 m ahead and 10 m to the side: range 14.1 m, depth 10 m.
    vertices = [carla.Location(10.0, 10.0, 0.0), carla.Location(11.0, 10.5, 1.0)]

    assert abs(_annotator().near_depth(vertices, _Camera()) - 10.0) < 1e-6


def test_off_axis_object_with_nothing_in_front_is_not_occluded() -> None:
    """Regression: range against planar depth dropped visible objects at 45 deg."""
    annotator = _annotator()
    vertices = [carla.Location(10.0, 10.0, 0.0)]
    depth = np.full((720, 1280), 10.0, dtype=np.float32)
    box = (1200.0, 300.0, 1260.0, 420.0)

    near_range = 2 ** 0.5 * 10.0
    assert annotator._is_occluded(box, near_range, depth)          # the old test
    assert not annotator._is_occluded(
        box, annotator.near_depth(vertices, _Camera()), depth)


def test_object_behind_a_wall_is_still_occluded() -> None:
    annotator = _annotator()
    vertices = [carla.Location(30.0, 0.0, 0.0)]
    depth = np.full((720, 1280), 8.0, dtype=np.float32)

    assert annotator._is_occluded((600.0, 300.0, 680.0, 420.0),
                                  annotator.near_depth(vertices, _Camera()), depth)


def test_parked_box_that_repeats_an_actor_box_is_skipped() -> None:
    actor = [BBox2D(100.0, 100.0, 200.0, 180.0, 2, 17)]

    assert duplicates_box((102.0, 101.0, 201.0, 182.0), 2, actor)
    assert not duplicates_box((102.0, 101.0, 201.0, 182.0), 3, actor)
    assert not duplicates_box((400.0, 100.0, 500.0, 180.0), 2, actor)


def test_parked_labels_map_to_road_user_classes() -> None:
    labels = parked_vehicle_labels()

    assert labels[carla.CityObjectLabel.Car] == 2
    assert set(labels.values()) <= {2, 3, 4}


def test_stepout_walker_may_stand_beside_the_lane() -> None:
    stepout = loop.parse_args(["--pedestrian", "stepout"])
    standing = loop.parse_args(["--pedestrian", "standing"])

    assert loop.spawn_lateral_limit(stepout) >= 6.0
    assert loop.spawn_lateral_limit(standing) == 2.0
    assert loop.occluded_behaviour(stepout.trigger_distance_m - 1.0,
                                   stepout.trigger_distance_m) == "occluded_walk"


def test_stepout_starts_when_the_walk_plus_entry_time_matches_arrival() -> None:
    # 5.4 m to the side, 1.4 m corridor: 4 m to walk at 1.4 m/s = 2.86 s.
    walk = (5.4 - 1.4) / loop.WALKER_SPEED_MPS
    speed = 10.0
    start_gap = (walk + 1.0) * speed
    assert loop.stepout_should_start(start_gap - 0.1, 5.4, speed, 1.4, 1.0)
    assert not loop.stepout_should_start(start_gap + 0.5, 5.4, speed, 1.4, 1.0)
    assert not loop.stepout_should_start(-2.0, 5.4, speed, 1.4, 1.0)
