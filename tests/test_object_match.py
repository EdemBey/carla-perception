"""Strict object match and walker choice (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import closed_loop as loop  # noqa: E402
from carla_utils.annotation_extractor import BBox2D  # noqa: E402
from perception.types import Box  # noqa: E402

PED = BBox2D(600.0, 300.0, 640.0, 400.0, 0, 7)


def test_centre_inside_but_low_iou_is_not_a_strict_match() -> None:
    """A small box at the pedestrian's centre passes the loose rule only."""
    small = Box(608.0, 328.0, 633.0, 372.0, 0.6, 4)   # area ratio 0.275, IoU 0.275

    assert loop.detection_matches(small, PED, classes=(0, 1, 4))
    assert not loop.detection_matches_strict(small, PED, classes=(0, 1, 4))


def test_overlapping_box_is_a_strict_match() -> None:
    box = Box(602.0, 305.0, 642.0, 398.0, 0.8, 0)

    assert loop.detection_matches_strict(box, PED, classes=(0, 1, 4))
    assert not loop.detection_matches_strict(box, PED, classes=(2,))


def test_walker_choice_is_library_first_by_default_and_seeded_when_random() -> None:
    ids = ["walker.pedestrian.0003", "walker.pedestrian.0001", "walker.pedestrian.0002"]

    # Library order, not sorted: the closed loop always took filter()[0].
    assert loop.choose_walker_blueprint(ids, None, 42) == "walker.pedestrian.0003"
    assert (loop.choose_walker_blueprint(ids, "random", 7)
            == loop.choose_walker_blueprint(ids, "random", 7))
    assert {loop.choose_walker_blueprint(ids, "random", s) for s in range(40)} == set(ids)


def test_match_frame_and_crop_are_written(tmp_path) -> None:
    import numpy as np
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    loop.save_match_frame(tmp_path / "first_object.png", frame,
                          Box(602.0, 305.0, 642.0, 398.0, 0.8, 0), PED)

    assert (tmp_path / "first_object.png").exists()
    assert (tmp_path / "first_object_crop.png").exists()


def test_random_child_draws_only_children() -> None:
    ids = ["walker.pedestrian.0001", "walker.pedestrian.0009", "walker.pedestrian.0010"]
    kids = ["walker.pedestrian.0009", "walker.pedestrian.0010"]

    picks = {loop.choose_walker_blueprint(ids, "random-child", s, kids) for s in range(30)}
    assert picks == set(kids)
