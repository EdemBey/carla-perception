"""Unit tests for per-user output paths."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.paths import run_dir, run_root, user_name  # noqa: E402


def test_user_name_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("CARLA_USER", "alice")
    assert user_name() == "alice"


def test_user_name_falls_back_to_account(monkeypatch) -> None:
    monkeypatch.delenv("CARLA_USER", raising=False)
    assert user_name()


def test_run_root_is_per_user(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CARLA_USER", "alice")
    assert run_root() == Path("runs/alice")


def test_run_dir_creates_the_directory(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CARLA_USER", "alice")
    path = run_dir("metrics")
    assert path == Path("runs/alice/metrics")
    assert path.is_dir()
