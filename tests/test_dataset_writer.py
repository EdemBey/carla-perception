"""Unit tests for dataset writing invariants (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.dataset_writer import DatasetWriter, max_episode_on_disk  # noqa: E402


class _SensorData:
    """Minimal stand-in for carla_utils.sensor_manager.SensorData."""

    def __init__(self) -> None:
        self.rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        self.depth = np.zeros((8, 8), dtype=np.float32)
        self.lidar = None


def _write(root: Path, split: str, episode: int, frame: int = 0) -> Path:
    path = root / "images" / split / f"ep{episode:03d}_f{frame:06d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


def test_episode_split_is_stable_and_per_episode(tmp_path: Path) -> None:
    first = DatasetWriter(tmp_path / "first", seed=42)
    second = DatasetWriter(tmp_path / "second", seed=42)

    for episode in (1, 2, 3, 100, 25001):
        split = first.split_for(episode)
        assert split in ("train", "val")
        # Deterministic across instances: the split is a pure function of
        # (seed, episode), so it can be reconstructed from the file names.
        assert second.split_for(episode) == split
        # Every call for the same episode returns the same answer.
        assert first.split_for(episode) == split


def test_max_episode_on_disk_handles_five_digit_episodes(tmp_path: Path) -> None:
    _write(tmp_path, "train", 25001)
    _write(tmp_path, "val", 25099)
    assert max_episode_on_disk(tmp_path) == 25099


def test_refuses_to_overwrite_an_existing_frame(tmp_path: Path) -> None:
    writer = DatasetWriter(tmp_path)
    episode = 1
    split = writer.split_for(episode)
    _write(tmp_path, split, episode, frame=0)

    try:
        writer.write_frame(_SensorData(), [], frame_id=0, episode_id=episode)
    except FileExistsError:
        return
    raise AssertionError("write_frame must refuse to overwrite an existing frame")


def test_empty_label_file_is_still_written(tmp_path: Path) -> None:
    writer = DatasetWriter(tmp_path)
    episode = 2
    split = writer.split_for(episode)

    image_path = writer.write_frame(_SensorData(), [], frame_id=0, episode_id=episode)

    assert image_path is not None
    label = tmp_path / "labels" / split / "ep002_f000000.txt"
    assert label.exists()
    assert label.read_text() == ""
    assert writer.empty_frames == 1


def test_manifest_counts_frames_written(tmp_path: Path) -> None:
    writer = DatasetWriter(tmp_path)
    episode = 3
    writer.write_frame(_SensorData(), [], frame_id=0, episode_id=episode)
    writer.write_frame(_SensorData(), [], frame_id=1, episode_id=episode)

    stats = writer.get_stats()
    assert stats["total_frames"] == 2
    assert stats["empty_frames"] == 2
