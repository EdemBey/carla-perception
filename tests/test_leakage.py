"""Unit tests for the leakage checker."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from check_leakage import check, parse_stem  # noqa: E402

EGO_HEADER = "episode,frame_id,sim_time,map,weather,friction,x,y,z,yaw,speed_mps\n"


def _touch(path: Path, content: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _ego_csv(path: Path, map_name: str, weather: str, x: float, y: float) -> None:
    _touch(path, EGO_HEADER + f"1,0,1.0,{map_name},{weather},2.0,{x},{y},0,0,5\n")


def _dataset(root: Path) -> Path:
    for split, episode in (("train", 1), ("val", 2)):
        stem = f"ep{episode:03d}_f000000"
        _touch(root / "images" / split / f"{stem}.jpg")
        _touch(root / "labels" / split / f"{stem}.txt", "0 0.5 0.5 0.1 0.2\n")
        _ego_csv(root / "telemetry" / f"ego_ep{episode:03d}.csv",
                 "Town01", "ClearNoon", x=float(episode * 10), y=0.0)
    return root


def test_parse_stem() -> None:
    assert parse_stem("ep012_f000345") == (12, 345)
    assert parse_stem("nonsense") is None


def test_clean_split_passes(tmp_path: Path) -> None:
    report = check(_dataset(tmp_path))
    assert report["hard_failures"] == []
    assert report["train"]["images"] == 1
    assert report["val"]["images"] == 1


def test_episode_in_both_splits_fails(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    _touch(root / "images" / "val" / "ep001_f000000.jpg")
    _touch(root / "labels" / "val" / "ep001_f000000.txt", "0 0.5 0.5 0.1 0.2\n")
    report = check(root)
    assert any("episodes in both splits" in item for item in report["hard_failures"])


def test_manifest_disagreement_fails(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    (root / "manifest.json").write_text(json.dumps({
        "frames": 2,
        "episodes": {"1": {"split": "val"}, "2": {"split": "val"}},
    }))
    report = check(root)
    assert any("manifest split contradicts" in item for item in report["hard_failures"])


def test_shared_spawn_point_is_reported(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    _ego_csv(root / "telemetry" / "ego_ep002.csv", "Town01", "ClearNoon", x=10.0, y=0.0)
    report = check(root)
    assert report["telemetry"]["shared_spawn_points"] == 1
    assert any("spawn points" in item for item in report["warnings"])
