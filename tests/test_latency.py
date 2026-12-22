"""Unit tests for command-latency injection in the closed loop."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from closed_loop import Scenario, delayed_command, parse_args  # noqa: E402
from control.braking import Command  # noqa: E402


def test_zero_latency_returns_command_from_this_tick() -> None:
    pending: list[tuple[float, Command]] = []
    cmd1 = Command(throttle=0.4, reason="tick1")
    pending.append((1.0, cmd1))
    assert delayed_command(pending, 1.0, 0.0) is cmd1

    cmd2 = Command(brake=1.0, reason="tick2")
    pending.append((1.05, cmd2))
    assert delayed_command(pending, 1.05, 0.0) is cmd2
    assert len(pending) == 1


def test_before_enough_ticks_returns_none() -> None:
    pending: list[tuple[float, Command]] = []
    for i in range(4):
        t_s = round(i * 0.05, 2)
        pending.append((t_s, Command(reason=f"t{i}")))
        assert delayed_command(pending, t_s, 0.2) is None
    assert len(pending) == 4


def test_200ms_at_20hz_returns_command_from_4_ticks_ago_and_drops_older() -> None:
    pending: list[tuple[float, Command]] = []
    cmds = [Command(throttle=0.1 * i, reason=f"t{i}") for i in range(7)]
    for i, cmd in enumerate(cmds):
        t_s = round(i * 0.05, 2)
        pending.append((t_s, cmd))
        out = delayed_command(pending, t_s, 0.2)
        if i < 4:
            assert out is None
        else:
            assert out is cmds[i - 4]
            # Entries older than the returned one are dropped; 5 entries remain (i-4 .. i).
            assert [entry[1] for entry in pending] == cmds[i - 4 : i + 1]


def test_scenario_and_cli_default_latency() -> None:
    assert Scenario().latency_ms == 0.0
    assert parse_args([]).latency_ms == 0.0
    assert parse_args(["--latency-ms", "200"]).latency_ms == 200.0
