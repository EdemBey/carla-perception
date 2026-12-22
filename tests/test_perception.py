"""Unit tests for the perception layer (no camera, no simulator)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.detector import COCO_TO_PROJECT  # noqa: E402
from perception.distance import (  # noqa: E402
    DEFAULT_HEIGHTS_M,
    MonocularDistance,
    focal_from_horizontal_fov,
)


def test_focal_from_fov_1280_90() -> None:
    focal = focal_from_horizontal_fov(1280, 90.0)
    assert math.isclose(focal, 640.0, rel_tol=1e-6)


def test_focal_from_fov_1920_90() -> None:
    focal = focal_from_horizontal_fov(1920, 90.0)
    assert math.isclose(focal, 960.0, rel_tol=1e-6)


def test_distance_inverts_pinhole() -> None:
    focal = 640.0
    real_height = 1.7
    distance = 20.0
    box_height = focal * real_height / distance

    estimator = MonocularDistance.from_fov(1280, 90.0)
    estimated = estimator.estimate(0, box_height)
    assert estimated is not None
    assert math.isclose(estimated, distance, rel_tol=1e-6)


def test_distance_scales_linearly_with_box_height() -> None:
    estimator = MonocularDistance.from_fov(1280, 90.0)
    near = estimator.estimate(2, 100.0)
    far = estimator.estimate(2, 50.0)
    assert near is not None and far is not None
    assert math.isclose(far, near * 2.0, rel_tol=1e-6)


def test_unknown_class_returns_none() -> None:
    estimator = MonocularDistance.from_fov(1280, 90.0)
    assert estimator.estimate(99, 100.0) is None


def test_tiny_box_returns_none() -> None:
    estimator = MonocularDistance.from_fov(1280, 90.0)
    assert estimator.estimate(0, 0.5) is None


def test_time_to_collision() -> None:
    estimator = MonocularDistance.from_fov(1280, 90.0)
    assert math.isclose(estimator.time_to_collision(10.0, 5.0), 2.0)
    # Zero relative speed must not divide by zero
    assert estimator.time_to_collision(10.0, 0.0) == 100.0


def test_default_heights_cover_all_classes() -> None:
    assert set(DEFAULT_HEIGHTS_M) == {0, 1, 2, 3, 4}
    assert all(value > 0 for value in DEFAULT_HEIGHTS_M.values())


def test_coco_motorcycle_does_not_become_a_truck() -> None:
    """COCO id 3 is a motorcycle. Project id 3 is a truck (3.20 m)."""
    assert COCO_TO_PROJECT[3] == 4
    assert COCO_TO_PROJECT[3] != 3

    estimator = MonocularDistance.from_fov(1280, 90.0)
    # The mapped id must use the motorcycle height, not the truck height.
    assert estimator.heights_m[COCO_TO_PROJECT[3]] == DEFAULT_HEIGHTS_M[4]
    assert DEFAULT_HEIGHTS_M[4] < DEFAULT_HEIGHTS_M[3]


def test_coco_vehicle_classes_map_to_the_five_project_classes() -> None:
    for coco_id in COCO_TO_PROJECT:
        assert COCO_TO_PROJECT[coco_id] in {0, 1, 2, 3, 4}
    assert COCO_TO_PROJECT[0] == 0   # person -> pedestrian
    assert COCO_TO_PROJECT[1] == 1   # bicycle -> cyclist
    assert COCO_TO_PROJECT[2] == 2   # car -> car
    assert COCO_TO_PROJECT[5] == 3   # bus -> truck
    assert COCO_TO_PROJECT[7] == 3   # truck -> truck


def test_unmapped_coco_class_is_dropped_not_misread() -> None:
    # COCO id 6 is a train; the project does not model it. The mapping must
    # have no entry, so a detector using it drops the box instead of guessing.
    assert 6 not in COCO_TO_PROJECT
    assert 8 not in COCO_TO_PROJECT


def test_unknown_class_is_reported_once() -> None:
    estimator = MonocularDistance.from_fov(1280, 90.0)
    assert estimator.estimate(42, 100.0) is None
    assert 42 in estimator._warned_classes
    # A second lookup must not warn again.
    warned = set(estimator._warned_classes)
    assert estimator.estimate(42, 100.0) is None
    assert estimator._warned_classes == warned



def _projected_box(true_range_m: float, height_m: float = 1.83,
                   pitch_deg: float = 15.0):
    """A box projected onto the image from a known range and height."""
    import math

    from perception.types import Box

    focal, cy, camera_height, image_h = 640.0, 360.0, 2.4, 720

    def row(drop_m: float) -> float:
        angle = math.atan(drop_m / true_range_m) - math.radians(pitch_deg)
        return cy + focal * math.tan(angle)

    return Box(x1=620.0, y1=row(camera_height - height_m), x2=680.0,
               y2=min(row(camera_height), image_h), confidence=0.9, class_id=0)


def test_ground_range_is_independent_of_the_object_height() -> None:
    estimator = MonocularDistance.from_fov(1280, 90.0, camera_pitch_deg=15.0)
    for height in (1.10, 1.83):
        measured = estimator.ground_range_m(_projected_box(6.0, height))
        assert measured is not None and abs(measured - 6.0) < 0.1


def test_a_child_is_not_reported_further_away_than_an_adult() -> None:
    # The 1.70 m height prior says a 1.10 m walker at 6 m is at 9.3 m; the
    # closed loop stopped 1.6 m too close because of exactly that.
    estimator = MonocularDistance.from_fov(1280, 90.0, camera_pitch_deg=15.0)
    adult = estimator.estimate_detail(_projected_box(6.0, 1.83))[0]
    child = estimator.estimate_detail(_projected_box(6.0, 1.10))[0]
    assert adult is not None and child is not None
    assert abs(child - adult) < 0.2


def test_a_truncated_box_is_reported_as_the_blind_zone() -> None:
    estimator = MonocularDistance.from_fov(1280, 90.0, camera_pitch_deg=15.0)
    box = _projected_box(1.5)

    distance, truncated = estimator.estimate_detail(box)

    assert truncated
    assert distance is not None and abs(distance - estimator.blind_zone_m) < 0.01
