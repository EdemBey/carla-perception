"""Unit tests for the sign/light label writer (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from carla_utils.sign_writer import yolo_line  # noqa: E402
from build_signs_dataset import split_episodes  # noqa: E402


def test_full_frame_box_is_normalised() -> None:
    line = yolo_line(0, (0.0, 0.0, 1280.0, 720.0), 1280, 720)
    assert line == "0 0.500000 0.500000 1.000000 1.000000"


def test_box_is_clipped_to_the_image() -> None:
    line = yolo_line(1, (-40.0, 300.0, 100.0, 500.0), 1280, 720)
    assert line is not None
    class_id, cx, cy, w, h = line.split()
    assert class_id == "1"
    assert float(w) == round(100.0 / 1280.0, 6)
    assert 0.0 < float(cx) < 0.1


def test_zero_area_box_is_dropped() -> None:
    assert yolo_line(0, (100.0, 100.0, 100.0, 200.0), 1280, 720) is None


def test_split_is_deterministic_and_disjoint() -> None:
    episodes = list(range(50))
    train_a, val_a = split_episodes(episodes, seed=42)
    train_b, val_b = split_episodes(episodes, seed=42)
    assert train_a == train_b and val_a == val_b
    assert not (train_a & val_a)
    assert train_a | val_a == set(episodes)
    assert len(val_a) == 10
