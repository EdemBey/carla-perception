"""Unit tests for the offline metrics (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from extract_metrics import (  # noqa: E402
    analyse_episode,
    percentile,
    relative_geometry,
    wilson_interval,
)


def test_relative_geometry_ahead() -> None:
    longitudinal, lateral = relative_geometry(0.0, 0.0, 0.0, 10.0, 0.0)
    assert abs(longitudinal - 10.0) < 1e-9
    assert abs(lateral) < 1e-9


def test_relative_geometry_to_the_right() -> None:
    longitudinal, lateral = relative_geometry(0.0, 0.0, 0.0, 0.0, 10.0)
    assert abs(longitudinal) < 1e-9
    assert abs(lateral - 10.0) < 1e-9


def test_relative_geometry_respects_yaw() -> None:
    # Yaw 90 means the ego points along +y, so an object on +y is straight ahead.
    longitudinal, lateral = relative_geometry(0.0, 0.0, 90.0, 0.0, 10.0)
    assert abs(longitudinal - 10.0) < 1e-9
    assert abs(lateral) < 1e-9


def test_percentile_edges() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 1.0) == 4.0
    assert abs(percentile(values, 0.5) - 2.5) < 1e-9
    assert percentile([], 0.5) is None


def test_wilson_interval_stays_in_range() -> None:
    low, high = wilson_interval(0, 5)
    assert 0.0 <= low <= high <= 1.0
    low, high = wilson_interval(5, 5)
    assert 0.0 <= low <= high <= 1.0
    assert low > 0.5


def _ego_row(frame: int, time: float, x: float, speed: float) -> dict:
    return {
        "frame_id": str(frame), "sim_time": str(time), "x": str(x), "y": "0.0",
        "yaw": "0.0", "speed_mps": str(speed),
    }


def _object_row(frame: int, time: float, x: float, actor: int = 7,
                class_id: int = 0) -> dict:
    return {
        "frame_id": str(frame), "sim_time": str(time), "actor_id": str(actor),
        "class_id": str(class_id), "world_x": str(x), "world_y": "0.0",
    }


def test_analyse_episode_exposure_and_ttc() -> None:
    episode = {
        "episode": 1,
        "meta": {"map": "Town01", "weather": "ClearNoon"},
        "ego": [
            _ego_row(0, 0.0, 0.0, 10.0),
            _ego_row(1, 0.5, 5.0, 10.0),
            _ego_row(2, 1.0, 10.0, 10.0),
        ],
        "objects": [
            _object_row(0, 0.0, 20.0),
            _object_row(1, 0.5, 20.0),
            _object_row(2, 1.0, 22.0),
        ],
    }
    result = analyse_episode(episode)

    assert abs(result["distance_m"] - 10.0) < 1e-9
    assert len(result["encounters"]) == 1
    encounter = result["encounters"][0]
    assert encounter["in_path"] is True
    assert abs(encounter["min_gap_m"] - 12.0) < 1e-9
    # Closing speed is 10 m/s and then 6 m/s, so TTC is 1.5 s and then 2.0 s.
    assert abs(encounter["min_ttc_s"] - 1.5) < 1e-6


def test_analyse_episode_counts_hard_braking() -> None:
    episode = {
        "episode": 2,
        "meta": {"map": "Town01", "weather": "ClearNoon"},
        "ego": [
            _ego_row(0, 0.0, 0.0, 10.0),
            _ego_row(1, 0.5, 5.0, 8.0),
            _ego_row(2, 1.0, 9.0, 6.0),
        ],
        "objects": [],
    }
    result = analyse_episode(episode)
    assert result["hard_brakes"] == 2


def test_object_behind_is_not_an_encounter() -> None:
    episode = {
        "episode": 3,
        "meta": {"map": "Town01", "weather": "ClearNoon"},
        "ego": [_ego_row(0, 0.0, 10.0, 10.0)],
        "objects": [_object_row(0, 0.0, 0.0)],
    }
    assert analyse_episode(episode)["encounters"] == []
