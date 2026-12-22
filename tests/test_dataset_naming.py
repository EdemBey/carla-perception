"""Unit tests for episode numbering and overwrite guards."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.dataset_writer import DatasetWriter, max_episode_on_disk  # noqa: E402


def _image(root: Path, split: str, episode: int, frame: int = 0) -> Path:
    path = root / "images" / split / f"ep{episode:03d}_f{frame:06d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


def test_empty_dataset_has_no_episodes(tmp_path: Path) -> None:
    assert max_episode_on_disk(tmp_path) == 0


def test_max_episode_spans_both_splits(tmp_path: Path) -> None:
    _image(tmp_path, "train", 5007)
    _image(tmp_path, "val", 5012)
    _image(tmp_path, "train", 5001)
    assert max_episode_on_disk(tmp_path) == 5012


def test_next_episode_continues_after_disk_maximum(tmp_path: Path) -> None:
    _image(tmp_path, "train", 5011)
    offset = 5006
    assert max(offset, max_episode_on_disk(tmp_path)) + 1 == 5012


class _FakeSensor:
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)


def test_write_frame_refuses_to_overwrite(tmp_path: Path) -> None:
    writer = DatasetWriter(tmp_path)
    split = writer.split_for(1)
    _image(tmp_path, split, 1)
    try:
        writer.write_frame(_FakeSensor(), [], frame_id=0, episode_id=1)
    except FileExistsError:
        return
    raise AssertionError("write_frame must refuse to overwrite an existing frame")
