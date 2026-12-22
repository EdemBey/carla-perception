"""Unit tests for the detector-miss fault window (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from closed_loop import Scenario, miss_state  # noqa: E402


def test_window_opens_at_fault_at_without_gap():
    started, blind = miss_state(1.9, None, 0.5, 40.0, None, fault_at=2.0)
    assert started is None and blind is False
    started, blind = miss_state(2.0, None, 0.5, 40.0, None, fault_at=2.0)
    assert started == 2.0 and blind is True


def test_window_closes_after_miss_seconds():
    started = 2.0
    assert miss_state(2.49, started, 0.5, 20.0, None, 2.0)[1] is True
    assert miss_state(2.5, started, 0.5, 20.0, None, 2.0)[1] is False


def test_gap_trigger_waits_for_the_distance():
    started, blind = miss_state(3.0, None, 0.5, 26.0, 25.0, 2.0)
    assert started is None and blind is False
    started, blind = miss_state(3.4, None, 0.5, 24.9, 25.0, 2.0)
    assert started == 3.4 and blind is True


def test_gap_trigger_ignores_a_pedestrian_behind():
    started, blind = miss_state(5.0, None, 0.5, -3.0, 25.0, 2.0)
    assert started is None and blind is False


def test_start_time_does_not_move_once_set():
    started, _ = miss_state(3.4, None, 0.5, 24.9, 25.0, 2.0)
    later, blind = miss_state(3.45, started, 0.5, 20.0, 25.0, 2.0)
    assert later == started
    assert blind is True


def test_scenario_defaults_and_cli():
    scenario = Scenario()
    assert scenario.fault == "none"
    assert scenario.miss_seconds == 0.5
    assert scenario.fault_gap is None

    from closed_loop import parse_args

    parsed = parse_args(["--fault", "detector_miss", "--miss-seconds", "1.0",
                         "--fault-gap", "25"])
    assert parsed.fault == "detector_miss"
    assert parsed.miss_seconds == 1.0
    assert parsed.fault_gap == 25.0
