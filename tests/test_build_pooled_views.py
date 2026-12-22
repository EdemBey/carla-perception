"""Unit tests for the scenario-level split (no simulator, no dataset)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from build_pooled_views import (  # noqa: E402
    assign_splits,
    episode_of,
    load_reuse_split,
    read_scenarios,
    scenario_key,
)


def test_assign_splits_is_deterministic_and_disjoint() -> None:
    keys = [("Town01", "ClearNoon", float(i), 0.0) for i in range(100)]

    first = assign_splits(keys, 0.2, 42)
    second = assign_splits(list(reversed(keys)), 0.2, 42)

    assert first == second
    assert sum(1 for value in first.values() if value == "val") == 20
    assert set(first.values()) == {"train", "val"}


def test_assign_splits_keeps_a_recurring_scenario_in_one_split() -> None:
    keys = [("Town05", "HardRain", 1.0, 2.0)] * 5

    assert len(set(assign_splits(keys, 0.2, 42).values())) == 1


def test_episode_of_handles_both_padding_styles() -> None:
    assert episode_of("ep024_f00012.jpg") == "24"
    assert episode_of("ep25001_f00012.jpg") == "25001"
    assert episode_of("not_a_frame.jpg") is None


def test_scenario_key_ignores_float_noise() -> None:
    assert scenario_key("Town01", "ClearNoon", 12.3000001, -4.7) == \
        scenario_key("Town01", "ClearNoon", 12.3, -4.7)


def test_scenario_key_tolerance_changes_the_key() -> None:
    close = scenario_key("Town01", "ClearNoon", 12.3, -4.7, tolerance_m=0.1)
    far = scenario_key("Town01", "ClearNoon", 12.36, -4.7, tolerance_m=0.1)
    assert close != far                       # 0.1 m: different start poses
    coarse = scenario_key("Town01", "ClearNoon", 12.3, -4.7, tolerance_m=0.5)
    coarse2 = scenario_key("Town01", "ClearNoon", 12.36, -4.7, tolerance_m=0.5)
    assert coarse == coarse2                  # 0.5 m: the same stretch of road


def test_namespaced_episode_ids_do_not_overwrite(tmp_path: Path) -> None:
    """Two datasets both number an episode 1; the merge must keep both."""
    for name, x in (("dataset_a", 0.0), ("dataset_b", 500.0)):
        telemetry = tmp_path / name / "telemetry"
        telemetry.mkdir(parents=True)
        (telemetry / "ego_ep001.csv").write_text(
            "map,weather,x,y\nTown01,ClearNoon,{},{}\n".format(x, 0.0))
    a = read_scenarios(tmp_path / "dataset_a")
    b = read_scenarios(tmp_path / "dataset_b")
    assert set(a) == {"dataset_a:1"}
    assert set(b) == {"dataset_b:1"}
    merged = {**a, **b}
    assert len(merged) == 2
    assert len(set(merged.values())) == 2


def _write_split(tmp_path: Path, tolerance: float, ignore_weather: bool,
                 entries: list[list]) -> Path:
    path = tmp_path / "split.json"
    path.write_text(json.dumps({
        "pose_tolerance_m": tolerance,
        "ignore_weather": ignore_weather,
        "scenario_split": entries,
    }))
    return path


def test_reused_split_round_trips_the_grid_key(tmp_path: Path) -> None:
    """The key is a rounded integer grid; reading it back as metres moved every
    key by 1/tolerance and made the reused split look empty."""
    key = scenario_key("Town01", "ClearNoon", 12.3, -4.7, 0.1, False)
    path = _write_split(tmp_path, 0.1, False, [[*key, "val"]])
    split = load_reuse_split(path, 0.1, False)
    assert split == {key: "val"}


def test_reused_split_without_weather_uses_a_shorter_key(tmp_path: Path) -> None:
    key = scenario_key("Town01", "ClearNoon", 12.3, -4.7, 0.1, True)
    path = _write_split(tmp_path, 0.1, True, [[*key, "train"]])
    assert load_reuse_split(path, 0.1, True) == {key: "train"}


def test_reused_split_refuses_a_different_tolerance(tmp_path: Path) -> None:
    key = scenario_key("Town01", "ClearNoon", 12.3, -4.7, 0.1, False)
    path = _write_split(tmp_path, 0.1, False, [[*key, "val"]])
    with pytest.raises(SystemExit):
        load_reuse_split(path, 0.5, False)


def test_reused_split_refuses_an_old_format(tmp_path: Path) -> None:
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"scenario_split": [["Town01", "ClearNoon", 12.3, -4.7, "val"]]}))
    with pytest.raises(SystemExit):
        load_reuse_split(path, 0.1, False)
