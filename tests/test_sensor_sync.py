"""Unit tests for sensor framing (no simulator).

These tests pin the contract that makes the image/pose check possible:
get_data returns the CARLA frame number together with the payload, drain()
clears the warm-up backlog, and get_data itself does not pretend to enforce a
match. collect_dataset is the component that drops a mismatched frame.
"""

from __future__ import annotations

import queue
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.sensor_manager import SensorManager  # noqa: E402


def _manager() -> SensorManager:
    """A SensorManager with only the queues get_data and drain touch."""
    manager = SensorManager.__new__(SensorManager)
    manager._rgb_queue = queue.Queue(maxsize=8)
    manager._depth_queue = queue.Queue(maxsize=8)
    manager._lidar_queue = queue.Queue(maxsize=8)
    return manager


def test_get_data_reports_the_frame_number() -> None:
    manager = _manager()
    manager._rgb_queue.put((110, "rgb"))
    manager._depth_queue.put((110, "depth"))
    manager._lidar_queue.put((110, "lidar"))

    data = manager.get_data(timeout=0.1)

    assert data.rgb == "rgb"
    assert data.depth == "depth"
    assert data.lidar == "lidar"
    assert data.rgb_frame == 110
    assert data.depth_frame == 110


def test_drain_empties_every_queue() -> None:
    manager = _manager()
    for sensor_queue in (manager._rgb_queue, manager._depth_queue, manager._lidar_queue):
        sensor_queue.put((1, "a"))
        sensor_queue.put((2, "b"))

    manager.drain()

    assert manager._rgb_queue.empty()
    assert manager._depth_queue.empty()
    assert manager._lidar_queue.empty()


def test_stale_frame_is_visible_to_the_caller() -> None:
    """get_data does not enforce a match: the collector must compare frames."""
    manager = _manager()
    manager._rgb_queue.put((100, "stale"))
    manager._depth_queue.put((100, "stale"))
    manager._lidar_queue.put((100, "stale"))

    data = manager.get_data(timeout=0.1)

    # The caller expected frame 110. get_data hands over 100 and says so.
    assert data.rgb_frame == 100
    assert data.rgb_frame != 110


def test_get_data_skips_older_frames_when_a_frame_is_expected() -> None:
    """Phase alignment: a stale frame must not be handed over as the current one."""
    manager = _manager()
    manager._rgb_queue.put((100, "stale"))
    manager._rgb_queue.put((110, "current"))
    manager._depth_queue.put((110, "depth"))
    manager._lidar_queue.put((110, "lidar"))

    data = manager.get_data(timeout=0.1, expected_frame=110)

    assert data.rgb_frame == 110
    assert data.rgb == "current"


def test_get_data_accepts_a_newer_frame_than_expected() -> None:
    manager = _manager()
    manager._rgb_queue.put((120, "newer"))
    manager._depth_queue.put((120, "depth"))
    manager._lidar_queue.put((120, "lidar"))

    data = manager.get_data(timeout=0.1, expected_frame=110)

    assert data.rgb_frame == 120


def test_timeout_returns_partial_data_without_raising() -> None:
    manager = _manager()
    manager._rgb_queue.put((5, "rgb"))

    data = manager.get_data(timeout=0.05)

    assert data.rgb == "rgb"
    assert data.rgb_frame == 5
    assert data.depth is None
