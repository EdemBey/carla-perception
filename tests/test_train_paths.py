"""Unit tests for the training output path (no GPU, no dataset).

Regression guard: ultralytics resolves a *relative* `project` against its own
runs_dir plus the task name. That silently sent a run to
runs/detect/runs/<user>/... inside the shared root, which AGENTS.md forbids.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import train as train_module  # noqa: E402


def test_project_dir_is_absolute() -> None:
    assert train_module.project_dir().is_absolute()


def test_project_dir_stays_under_the_per_user_root() -> None:
    path = train_module.project_dir()

    assert path.parent.name != "detect"
    assert path.name == "train"
    assert path.parent.name == train_module.run_root().name
    assert "runs" in path.parts


def test_project_dir_does_not_contain_a_nested_runs_segment() -> None:
    # The old bug produced .../runs/detect/runs/<user>/train.
    path = train_module.project_dir()

    runs_positions = [index for index, part in enumerate(path.parts) if part == "runs"]
    assert len(runs_positions) == 1
    assert "detect" not in path.parts
