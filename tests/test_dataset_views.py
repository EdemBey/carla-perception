"""Unit tests for the derived dataset views (no simulator, no real dataset)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_dataset_views as views  # noqa: E402

EPISODE = 1
FRAME = 0

EGO_HEADER = ("episode,frame_id,sim_time,map,weather,friction,x,y,z,yaw,"
              "speed_mps,accel_mps2,angular_speed,throttle,brake,steer,num_objects")
OBJECT_HEADER = ("episode,frame_id,sim_time,actor_id,type_id,class_id,distance_m,"
                 "world_x,world_y,world_z,bbox_x1,bbox_y1,bbox_x2,bbox_y2,bbox_area")


def _label_line(cx_px: float, cy_px: float) -> str:
    return f"0 {cx_px / 1280:.6f} {cy_px / 720:.6f} 0.100000 0.100000"


def _make_dataset(root: Path, *, weather: str = "DenseFog",
                  boxes: list[tuple[float, float, float]]) -> Path:
    """Builds a one-frame dataset. `boxes` are (cx_px, cy_px, distance_m)."""
    (root / "telemetry").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "val").mkdir(parents=True)
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "val").mkdir(parents=True)

    stem = f"ep{EPISODE:03d}_f{FRAME:06d}"
    (root / "images" / "train" / f"{stem}.jpg").write_text("")
    (root / "images" / "val" / f"{stem}.jpg").write_text("")

    (root / "telemetry" / f"ego_ep{EPISODE:03d}.csv").write_text(
        EGO_HEADER + "\n"
        f"{EPISODE},{FRAME},0.0,Town01,{weather},2.0,0,0,0,0,0,0,0,0,0,0,{len(boxes)}\n"
    )
    (root / "telemetry" / f"meta_ep{EPISODE:03d}.json").write_text(
        f'{{"episode": {EPISODE}, "map": "Town01", "weather": "{weather}", '
        f'"friction": 2.0, "frames": 1, "objects": {len(boxes)}}}'
    )

    rows = []
    lines = []
    for actor_id, (cx, cy, distance) in enumerate(boxes, start=1):
        rows.append(
            f"{EPISODE},{FRAME},0.0,{actor_id},walker.pedestrian.0001,0,{distance},"
            f"0,0,0,{cx - 10:.1f},{cy - 10:.1f},{cx + 10:.1f},{cy + 10:.1f},400.0"
        )
        lines.append(_label_line(cx, cy))
    (root / "telemetry" / f"objects_ep{EPISODE:03d}.csv").write_text(
        OBJECT_HEADER + "\n" + "\n".join(rows) + "\n"
    )
    (root / "labels" / "train" / f"{stem}.txt").write_text("\n".join(lines))
    (root / "labels" / "val" / f"{stem}.txt").write_text("\n".join(lines))
    return root


def _train_label(root: Path) -> str:
    stem = f"ep{EPISODE:03d}_f{FRAME:06d}"
    return (root / "labels" / "train" / f"{stem}.txt").read_text()


def test_boxes_beyond_the_cutoff_are_dropped(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0),
                                                      (800.0, 300.0, 30.0)])
    output = tmp_path / "views"

    views.build_train_visible(dataset, output, {"DenseFog": 15.0})

    kept = _train_label(output / "train-visible").strip().splitlines()
    assert len(kept) == 1
    # The 8 m box survives; the 30 m box in fog is removed.
    assert abs(float(kept[0].split()[1]) - 400.0 / 1280) < 1e-6


def test_near_box_survives_the_cutoff(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0)])
    output = tmp_path / "views"

    views.build_train_visible(dataset, output, {"DenseFog": 15.0})

    assert len(_train_label(output / "train-visible").strip().splitlines()) == 1


def test_unmatched_box_is_kept_not_dropped(tmp_path: Path) -> None:
    # A low unmatched rate is tolerated; the unmatched box must survive.
    boxes = [(100.0 + 18.0 * index, 300.0, 8.0) for index in range(60)]
    dataset = _make_dataset(tmp_path / "data", boxes=boxes)
    stem = f"ep{EPISODE:03d}_f{FRAME:06d}"
    label_path = dataset / "labels" / "train" / f"{stem}.txt"
    label_path.write_text(label_path.read_text() + "\n" + _label_line(1270.0, 700.0))
    output = tmp_path / "views"

    views.build_train_visible(dataset, output, {"DenseFog": 15.0})

    kept = _train_label(output / "train-visible").strip().splitlines()
    assert len(kept) == 61          # 60 matched + 1 unmatched, none deleted


def test_a_broken_join_aborts_the_build(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0)])
    stem = f"ep{EPISODE:03d}_f{FRAME:06d}"
    # Every label line now misses its telemetry box: the join is broken.
    (dataset / "labels" / "train" / f"{stem}.txt").write_text(_label_line(1000.0, 600.0))
    output = tmp_path / "views"

    with pytest.raises(SystemExit):
        views.build_train_visible(dataset, output, {})


def test_refuses_to_write_inside_the_dataset(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0)])

    with pytest.raises(SystemExit):
        views.ensure_outside_dataset(dataset / "views", dataset)

    with pytest.raises(SystemExit):
        views.ensure_outside_dataset(tmp_path / "dataset_derived", dataset)


def test_dataset_yaml_lists_the_five_classes(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0)])
    output = tmp_path / "views"

    views.build_train_visible(dataset, output, {})

    text = (output / "train-visible" / "dataset.yaml").read_text()
    for name in ("pedestrian", "cyclist", "car", "truck", "motorcycle"):
        assert name in text


def test_view_images_are_not_symlinks(tmp_path: Path) -> None:
    """A directory symlink lets ultralytics escape the view and read the source.

    That bug made every band view evaluate the full source val set. Hard links
    have no indirection, so the resolved image path stays inside the view.
    """
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0)])
    output = tmp_path / "views"

    views.build_train_visible(dataset, output, {})
    views.build_val_bands(dataset, output)

    for view_name in ("train-visible", "band_0_12"):
        for split in ("train", "val"):
            directory = output / view_name / "images" / split
            if not directory.exists():
                continue
            assert not directory.is_symlink()
            for image in directory.glob("*.jpg"):
                assert not image.is_symlink()
                assert output.resolve() in image.resolve().parents


def test_verify_rejects_an_image_that_escapes_the_view(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0)])
    view = tmp_path / "broken"
    (view / "images").mkdir(parents=True)
    (view / "labels" / "val").mkdir(parents=True)
    os.symlink((dataset / "images" / "val").resolve(), view / "images" / "val")

    with pytest.raises(SystemExit):
        views.verify_label_resolution(view, "val")


def _parked_car_line(cx: float, cy: float, w: float = 0.1, h: float = 0.1) -> str:
    return f"2 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def test_depth_distance_of_a_centred_vehicle(tmp_path: Path) -> None:
    import numpy as np
    path = tmp_path / "frame.npy"
    np.save(path, np.full((720, 1280), 10.0, dtype=np.float16))

    distance = views.depth_distance(path, _parked_car_line(0.5, 0.5))

    assert distance == pytest.approx(10.0 + views.DEPTH_OFFSET_M[2], abs=0.01)


def test_depth_distance_ignores_pedestrians_and_missing_depth(tmp_path: Path) -> None:
    import numpy as np
    path = tmp_path / "frame.npy"
    np.save(path, np.full((720, 1280), 10.0, dtype=np.float16))

    assert views.depth_distance(path, _label_line(640.0, 360.0)) is None
    assert views.depth_distance(tmp_path / "missing.npy", _parked_car_line(0.5, 0.5)) is None


def test_parked_car_in_fog_is_filtered_by_depth(tmp_path: Path) -> None:
    import numpy as np
    dataset = _make_dataset(tmp_path / "data", boxes=[(400.0, 300.0, 8.0)])
    stem = f"ep{EPISODE:03d}_f{FRAME:06d}"
    depth = np.full((720, 1280), 40.0, dtype=np.float16)
    depth[300:420, 900:1100] = 5.0          # a near parked car on the right
    (dataset / "depth" / "train").mkdir(parents=True)
    np.save(dataset / "depth" / "train" / f"{stem}.npy", depth)
    label_path = dataset / "labels" / "train" / f"{stem}.txt"
    near = _parked_car_line(1000 / 1280, 360 / 720)
    far = _parked_car_line(200 / 1280, 600 / 720)
    label_path.write_text(label_path.read_text() + "\n" + near + "\n" + far)
    output = tmp_path / "views"

    # Without the depth fallback 2 of 3 lines are unmatched and the build aborts.
    views.build_train_visible(dataset, output, {"DenseFog": 15.0})

    kept = _train_label(output / "train-visible").strip().splitlines()
    assert near in kept and far not in kept and len(kept) == 2
