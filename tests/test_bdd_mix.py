"""Unit tests for the BDD100K -> YOLO label conversion of the CARLA+BDD mix."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_bdd_mix as mix  # noqa: E402


def box(x1: float, y1: float, x2: float, y2: float) -> dict:
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def test_boxes_are_clipped_and_normalised_and_unknown_classes_dropped() -> None:
    lines = mix.yolo_lines([
        {"category": "person", "box2d": box(1200, 600, 1300, 800)},   # runs off the corner
        {"category": "traffic sign", "box2d": box(10, 10, 20, 20)},
        {"category": "lane", "poly2d": []},
    ])

    assert len(lines) == 1
    values = [float(v) for v in lines[0].split()]
    assert values == pytest.approx([0, 1240 / 1280, 660 / 720, 80 / 1280, 120 / 720], abs=1e-6)


def test_rider_merges_into_its_bike_and_lone_parts_are_dropped() -> None:
    boxes = mix.project_boxes([
        {"category": "bike", "box2d": box(100, 300, 200, 400)},
        {"category": "rider", "box2d": box(110, 200, 190, 350)},
        {"category": "bike", "box2d": box(800, 300, 900, 400)},     # parked, no rider
        {"category": "rider", "box2d": box(500, 100, 550, 200)},    # no bike under it
    ])

    assert boxes == [(1, box(100, 200, 200, 400))]


def test_bdd_limit_caps_train_and_preserves_val(tmp_path: Path) -> None:
    import json, zipfile
    carla = tmp_path / "carla"
    (carla / "images/train").mkdir(parents=True)
    (carla / "labels/train").mkdir(parents=True)
    (carla / "images/train/c0.jpg").write_bytes(b"img")
    (carla / "labels/train/c0.txt").write_text("")

    bdd = tmp_path / "bdd"
    img_dir = bdd / "bdd100k/images/100k/train"
    img_dir.mkdir(parents=True)
    with zipfile.ZipFile(bdd / "bdd100k_labels.zip", "w") as zf:
        for i in range(6):
            (img_dir / f"b{i}.jpg").write_bytes(b"img")
            zf.writestr(f"labels/train/b{i}.json", json.dumps({"labels": []}))

    out_full = tmp_path / "out_full"
    out_lim = tmp_path / "out_lim"
    mix.main(["--carla", str(carla), "--bdd", str(bdd), "--out", str(out_full), "--val-images", "2"])
    mix.main(["--carla", str(carla), "--bdd", str(bdd), "--out", str(out_lim), "--val-images", "2", "--bdd-limit", "2"])

    s_full = json.loads((out_full / "summary.json").read_text())
    s_lim = json.loads((out_lim / "summary.json").read_text())
    assert s_full["bdd_val"] == s_lim["bdd_val"] == 2
    assert s_full["bdd_train"] == 4
    assert s_lim["bdd_train"] == 2
    assert sorted(p.name for p in (out_full / "images/val").iterdir()) == sorted(p.name for p in (out_lim / "images/val").iterdir())
