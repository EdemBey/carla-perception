"""Unit tests for the decision-log replay (no simulator)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import analyse_decisions as replay  # noqa: E402


def _row(state: str, distance: str = "", brake: str = "0.0",
         reason: str = "") -> dict:
    return {"state": state, "distance_m": distance, "brake": brake, "reason": reason}


def test_state_shares_sum_to_one() -> None:
    rows = [_row("normal")] * 6 + [_row("caution")] * 3 + [_row("emergency")]

    summary = replay.summarise_decisions(rows)

    assert sum(summary["shares"].values()) == pytest.approx(1.0)
    assert summary["shares"]["normal"] == 0.6
    assert summary["shares"]["caution"] == 0.3
    assert summary["shares"]["emergency"] == 0.1


def test_a_log_that_never_reaches_emergency_is_reported() -> None:
    rows = [_row("normal")] * 5 + [_row("caution", distance="0.8")] * 5

    summary = replay.summarise_decisions(rows)

    assert summary["emergency_reached"] is False
    assert summary["min_distance_caution_m"] == 0.8


def test_closest_approach_is_tracked_per_state() -> None:
    rows = [
        _row("normal", distance="20.0"),
        _row("normal", distance="15.5"),
        _row("caution", distance="9.0"),
        _row("caution", distance="4.2"),
        _row("emergency", distance="1.0"),
    ]

    summary = replay.summarise_decisions(rows)

    assert summary["min_distance_normal_m"] == 15.5
    assert summary["min_distance_caution_m"] == 4.2


def test_required_deceleration_is_parsed_from_the_reason() -> None:
    assert replay.parse_required_decel("caution, ttc 2.49 s, need 1.1 m/s2") == 1.1
    assert replay.parse_required_decel("emergency stop engaged") is None
    assert replay.parse_required_decel("") is None


def test_required_deceleration_range_is_reported() -> None:
    rows = [
        _row("caution", reason="caution, ttc 2.0 s, need 1.4 m/s2"),
        _row("caution", reason="caution, ttc 1.0 s, need 0.9 m/s2"),
    ]

    summary = replay.summarise_decisions(rows)

    assert summary["min_required_decel_mps2"] == 0.9
    assert summary["max_required_decel_mps2"] == 1.4


def test_a_directory_without_decisions_is_reported(tmp_path: Path) -> None:
    good = tmp_path / "closed_loop_oracle_1"
    good.mkdir()
    (good / "decisions.csv").write_text(
        "wall_time_s,sim_time_s,state,throttle,brake,steer,distance_m,ttc_s,"
        "num_objects,reason\n0.1,1.0,normal,0.4,0.0,0.0,20.0,2.0,1,\"clear\"\n")
    (good / "scenario.json").write_text(json.dumps({"detector": "oracle", "speed": 5.0}))
    broken = tmp_path / "closed_loop_oracle_2"
    broken.mkdir()

    runs, missing = replay.load_runs(tmp_path)

    assert len(runs) == 1
    assert runs[0]["speed"] == 5.0
    assert missing == ["closed_loop_oracle_2"]


def test_speed_filter_selects_one_speed(tmp_path: Path) -> None:
    for index, speed in enumerate((5.0, 10.0), start=1):
        directory = tmp_path / f"closed_loop_oracle_{index}"
        directory.mkdir()
        (directory / "decisions.csv").write_text(
            "wall_time_s,sim_time_s,state,throttle,brake,steer,distance_m,ttc_s,"
            "num_objects,reason\n0.1,1.0,normal,0.4,0.0,0.0,20.0,2.0,1,\"clear\"\n")
        (directory / "scenario.json").write_text(
            json.dumps({"detector": "oracle", "speed": speed}))

    runs, _ = replay.load_runs(tmp_path, speed=5.0)

    assert len(runs) == 1
    assert runs[0]["speed"] == 5.0


def test_rolling_hold_is_not_counted_as_emergency() -> None:
    """Rolling under the hold brake is now labelled emergency, but its reason
    still starts with ``hold:``; old logs called it hold and never counted it."""
    braking = [_row("normal"), _row("emergency", reason="need 7.2 m/s2")]
    rolling = [_row("normal"), _row("emergency", reason="hold: object 1.0 m ahead")]

    assert replay.summarise_decisions(braking)["emergency_reached"] is True
    assert replay.summarise_decisions(rolling)["emergency_reached"] is False
