"""Unit tests for the in-path standing-pedestrian audit."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_inpath_pedestrians as audit  # noqa: E402

EGO_HEADER = ("episode,frame_id,sim_time,map,weather,friction,x,y,z,yaw,"
              "speed_mps,accel_mps2,angular_speed,throttle,brake,steer,num_objects")
OBJECT_HEADER = ("episode,frame_id,sim_time,actor_id,type_id,class_id,distance_m,"
                 "world_x,world_y,world_z,bbox_x1,bbox_y1,bbox_x2,bbox_y2,bbox_area")


def _write(tmp_path: Path, pedestrian_positions: dict[int, tuple[float, float]],
           speed: float = 0.1) -> tuple[Path, Path]:
    """Ego at the origin facing +x; one pedestrian seen in frames 0 and 1."""
    ego = tmp_path / "ego_ep001.csv"
    objects = tmp_path / "objects_ep001.csv"

    ego_lines = [EGO_HEADER]
    object_lines = [OBJECT_HEADER]
    for frame_id in (0, 1):
        ego_lines.append(
            f"1,{frame_id},0.0,Town01,ClearNoon,2.0,0,0,0,0,{speed},0,0,0,0,0,1")
        x, y = pedestrian_positions[frame_id]
        object_lines.append(
            f"1,{frame_id},0.0,42,walker.pedestrian.0001,0,{x},"
            f"{x},{y},0,0,0,10,10,100")

    ego.write_text("\n".join(ego_lines) + "\n")
    objects.write_text("\n".join(object_lines) + "\n")
    return ego, objects


def test_pedestrian_on_the_sidewalk_is_not_counted(tmp_path: Path) -> None:
    ego, objects = _write(tmp_path, {0: (8.0, 4.8), 1: (8.0, 4.8)})

    result = audit.analyse_episode(ego, objects)

    assert result["stopped_frames"] == 2
    assert result["in_path_frames"] == 0


def test_pedestrian_in_the_lane_is_counted(tmp_path: Path) -> None:
    ego, objects = _write(tmp_path, {0: (8.0, 1.0), 1: (8.0, 1.0)})

    result = audit.analyse_episode(ego, objects)

    assert result["stopped_frames"] == 2
    assert result["in_path_frames"] == 2


def test_moving_pedestrian_is_not_counted(tmp_path: Path) -> None:
    # 2 m between frames: clearly walking, not standing.
    ego, objects = _write(tmp_path, {0: (8.0, 0.0), 1: (8.0, 2.0)})

    result = audit.analyse_episode(ego, objects)

    assert result["in_path_frames"] == 0


def test_pedestrian_beyond_twelve_metres_is_not_counted(tmp_path: Path) -> None:
    ego, objects = _write(tmp_path, {0: (20.0, 0.5), 1: (20.0, 0.5)})

    result = audit.analyse_episode(ego, objects)

    assert result["in_path_frames"] == 0


def test_moving_ego_frames_are_skipped(tmp_path: Path) -> None:
    ego, objects = _write(tmp_path, {0: (8.0, 0.5), 1: (8.0, 0.5)}, speed=5.0)

    result = audit.analyse_episode(ego, objects)

    assert result["stopped_frames"] == 0
    assert result["in_path_frames"] == 0


def test_percentile_handles_empty_input() -> None:
    import math

    assert math.isnan(audit.percentile([], 0.5))
