"""Unit tests for the collection status report."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from collection_status import analyse, format_status, is_healthy  # noqa: E402

EGO_HEADER = "frame_id,sim_time,x,y,yaw,speed_mps\n"
OBJECT_HEADER = "frame_id,class_id,actor_id,sim_time,world_x,world_y,distance_m\n"


def _dataset(root: Path, labels: int = 3, meta: bool = True) -> Path:
    telemetry = root / "telemetry"
    telemetry.mkdir()
    (telemetry / "ego_ep001.csv").write_text(
        EGO_HEADER
        + "0,0.0,0,0,0,10\n"
        + "1,0.5,5,0,0,10\n"
        + "2,1.0,10,0,0,10\n"
    )
    (telemetry / "objects_ep001.csv").write_text(
        OBJECT_HEADER
        + "0,0,1,0.0,20,0,20\n"
        + "1,0,1,0.5,15,0,15\n"
        + "2,0,1,1.0,10,0,10\n"
        + "0,0,2,0.0,10,0,10\n"
        + "1,0,2,2.0,10,0,10\n"
        + "2,0,2,4.0,10,0,10\n"
    )
    if labels:
        labels_dir = root / "labels" / "train"
        labels_dir.mkdir(parents=True)
        for index in range(labels):
            (labels_dir / f"ep001_f{index:06d}.txt").write_text(
                "0 0.5 0.5 0.1 0.2\n"
            )
    if meta:
        (telemetry / "meta_ep001.json").write_text("{}")
    return root


def test_analyse_counts_exposure_and_stationary_pedestrians(tmp_path: Path) -> None:
    stats = analyse(_dataset(tmp_path))
    assert stats["episodes"] == 1
    assert stats["frames"] == 3
    assert abs(stats["distance_km"] - 0.01) < 1e-9
    assert stats["pedestrian_tracks"] == 2
    assert stats["stationary"] == 1
    assert stats["stationary_within_30m"] == 1
    assert stats["stationary_share"] == 0.5
    assert stats["stationary_in_path"] == 1
    assert stats["stationary_in_path_share"] == 0.5
    assert stats["stopped_share"] == 0.0


def test_analyse_counts_classes_and_empty_frames(tmp_path: Path) -> None:
    stats = analyse(_dataset(tmp_path, labels=3))
    assert stats["label_frames"] == 3
    assert stats["empty_labels"] == 0
    assert stats["empty_share"] == 0.0
    assert stats["class_counts"] == {"pedestrian": 3}
    assert stats["pedestrian_share"] == 1.0
    assert stats["frame_mismatch"] == []


def test_integrity_mismatch_is_reported(tmp_path: Path) -> None:
    stats = analyse(_dataset(tmp_path, labels=2))
    assert stats["frame_mismatch"] == [
        {"episode": 1, "telemetry": 3, "labels": 2}
    ]
    assert is_healthy(stats) is False


def test_format_warns_about_many_stationary_pedestrians(tmp_path: Path) -> None:
    text = format_status(analyse(_dataset(tmp_path)))
    assert "WARN" in text
    assert "50.0%" in text


def test_quality_gate() -> None:
    assert is_healthy({
        "stopped_share": 0.1,
        "stationary_in_path_share": 0.01,
        "empty_share": 0.1,
        "pedestrian_share": 0.4,
        "frame_mismatch": [],
    }) is True
    assert is_healthy({
        "stopped_share": 0.9,
        "stationary_in_path_share": 0.01,
        "empty_share": 0.1,
        "pedestrian_share": 0.4,
        "frame_mismatch": [],
    }) is False
    assert is_healthy({
        "stopped_share": 0.1,
        "stationary_in_path_share": 0.5,
        "empty_share": 0.1,
        "pedestrian_share": 0.4,
        "frame_mismatch": [],
    }) is False
    assert is_healthy({
        "stopped_share": 0.1,
        "stationary_in_path_share": 0.01,
        "empty_share": 0.1,
        "pedestrian_share": 0.1,
        "frame_mismatch": [],
    }) is False
    assert is_healthy({
        "stopped_share": 0.1,
        "stationary_in_path_share": 0.01,
        "empty_share": 0.1,
        "pedestrian_share": 0.4,
        "frame_mismatch": [{"episode": 1}],
    }) is False
