"""Unit tests for collision logging and the occlusion trigger (no simulator)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import closed_loop as loop  # noqa: E402


def test_collision_log_records_one_row_per_event(tmp_path: Path) -> None:
    events = [
        {"frame": 120, "other_type_id": "walker.pedestrian.0001",
         "ego_speed_mps": 4.8, "impulse": 12.5},
        {"frame": 135, "other_type_id": "walker.pedestrian.0001",
         "ego_speed_mps": 3.1, "impulse": 8.0},
    ]
    path = tmp_path / "collisions.csv"

    loop.write_collisions(path, events)

    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["other_type_id"] == "walker.pedestrian.0001"
    assert rows[1]["ego_speed_mps"] == "3.1"


def test_collision_log_is_written_even_with_no_events(tmp_path: Path) -> None:
    path = tmp_path / "collisions.csv"

    loop.write_collisions(path, [])

    assert path.exists()
    with path.open(newline="") as handle:
        assert list(csv.DictReader(handle)) == []


def test_occluded_pedestrian_stands_beyond_the_trigger() -> None:
    assert loop.occluded_behaviour(25.0, 18.0) == "standing"


def test_occluded_pedestrian_walks_inside_the_trigger() -> None:
    assert loop.occluded_behaviour(12.0, 18.0) == "occluded_walk"


def test_occluded_pedestrian_does_not_walk_once_passed() -> None:
    # Negative longitudinal means the ego has driven past it.
    assert loop.occluded_behaviour(-3.0, 18.0) == "standing"


def test_occluded_is_an_accepted_pedestrian_mode() -> None:
    scenario = loop.parse_args(["--detector", "oracle", "--pedestrian", "occluded"])

    assert scenario.pedestrian == "occluded"
    assert scenario.trigger_distance_m > 0.0
    assert scenario.lateral_offset_m > 0.0
    assert scenario.occluder_offset_m > 0.0
