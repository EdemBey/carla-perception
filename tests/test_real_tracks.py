"""Unit tests for the real-sequence range evaluator (no model, no images)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import evaluate_real_tracks as rt  # noqa: E402


def test_first_confirmed_needs_two_of_three_frames() -> None:
    history = [(40.0, True), (38.0, False), (36.0, False), (34.0, True), (32.0, True)]

    # 40 m alone is one hit in three; the rule is first met at 32 m.
    assert rt.first_confirmed(history) == 32.0
    assert rt.first_confirmed([(30.0, True), (29.0, False), (28.0, False)]) is None


def test_labels_keep_pedestrians_with_planar_distance(tmp_path: Path) -> None:
    path = tmp_path / "0000.txt"
    path.write_text(
        "0 1 Pedestrian 0 0 -1 100 120 140 220 1.7 0.6 0.8 3.0 1.6 4.0 0.0\n"
        "0 2 Car 0 0 -1 300 120 400 220 1.5 1.6 3.9 -2.0 1.6 20.0 0.0\n"
        "1 -1 DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10\n")

    frames = rt.load_sequence_labels(path)

    assert list(frames) == [0] and len(frames[0]) == 1
    assert frames[0][0]["track"] == 1
    assert abs(frames[0][0]["distance"] - 5.0) < 1e-9


def test_jaad_annotations_give_boxes_crossing_point_and_conditions(tmp_path: Path) -> None:
    import evaluate_jaad as jaad
    ann = tmp_path / "video_0001.xml"
    ann.write_text(
        "<annotations><meta><task><video_attributes><time_of_day>nighttime</time_of_day>"
        "<weather>rain</weather></video_attributes></task></meta>"
        "<track label=\"pedestrian\"><box frame=\"3\" outside=\"0\" xtl=\"1\" ytl=\"2\" xbr=\"11\" ybr=\"42\">"
        "<attribute name=\"id\">0_1_1b</attribute><attribute name=\"occlusion\">part</attribute></box></track>"
        "</annotations>")
    attr = tmp_path / "video_0001_attributes.xml"
    attr.write_text("<ped_attributes><pedestrian id=\"0_1_1b\" crossing=\"1\" crossing_point=\"90\" />"
                    "<pedestrian id=\"x\" crossing=\"-1\" crossing_point=\"-1\" /></ped_attributes>")

    video = jaad.load_video(ann, attr)

    assert video["time_of_day"] == "nighttime" and video["weather"] == "rain"
    assert video["boxes"]["0_1_1b"][3] == {"box": [1.0, 2.0, 11.0, 42.0], "occluded": True}
    assert video["crossing"] == {"0_1_1b": 90}


def test_nuscenes_projection_of_a_box_ahead() -> None:
    import numpy as np
    import evaluate_nuscenes as ns
    identity = [1.0, 0.0, 0.0, 0.0]
    # A camera at the origin looking along +z sees a 1 m cube centred 10 m ahead.
    corners = ns.box_corners([0.0, 0.0, 10.0], [1.0, 1.0, 1.0], identity)
    intrinsic = np.array([[1000.0, 0, 800.0], [0, 1000.0, 450.0], [0, 0, 1.0]])

    box = ns.project_box(corners, intrinsic, 1600, 900)

    assert box is not None
    assert abs((box[0] + box[2]) / 2 - 800.0) < 1e-6
    assert abs((box[1] + box[3]) / 2 - 450.0) < 1e-6
    # Behind the camera: no box.
    assert ns.project_box(ns.box_corners([0.0, 0.0, -10.0], [1.0, 1.0, 1.0], identity),
                          intrinsic, 1600, 900) is None
    assert ns.condition_of("Night, rain, peds") == "night"
    assert ns.condition_of("Rain, intersection") == "rain"


def test_bdd_frames_keep_pedestrians_and_conditions(tmp_path: Path) -> None:
    import json
    import evaluate_bdd as bdd
    path = tmp_path / "det_val.json"
    path.write_text(json.dumps([{
        "name": "a.jpg", "attributes": {"weather": "rainy", "timeofday": "night"},
        "labels": [
            {"category": "pedestrian", "box2d": {"x1": 1, "y1": 2, "x2": 11, "y2": 42},
             "attributes": {"occluded": True}},
            {"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}},
        ]}]))

    frames = bdd.load_frames(path)

    assert frames[0]["weather"] == "rainy" and frames[0]["timeofday"] == "night"
    assert frames[0]["pedestrians"] == [{"box": [1, 2, 11, 42], "occluded": True}]
    assert "night/rainy" in bdd.groups_of(frames[0])


def test_policy_replay_evaluates_corridor_entry_and_ego_speed(tmp_path: Path) -> None:
    import replay_policy_real_tracks as rp
    tr = tmp_path / "training"
    (tr / "label_02").mkdir(parents=True)
    (tr / "oxts").mkdir(parents=True)
    # 2 frames, lat=0, lon steps by 1m along equator -> v = 10 m/s at dt=0.1s
    dlon = 1.0 / (6378137.0 * 3.141592653589793 / 180.0)
    (tr / "oxts" / "0000.txt").write_text(f"0.0 0.0 0 0 0 0\n0.0 {dlon} 0 0 0 0\n")
    # Track 1: outside corridor at f=0 (x=2.0), inside at f=1 (x=0.5, z=20.0)
    (tr / "label_02" / "0000.txt").write_text(
        "0 1 Pedestrian 0 0 -1 0 0 10 10 1.7 0.6 0.8 2.0 1.6 25.0 0.0\n"
        "1 1 Pedestrian 0 0 -1 0 0 10 10 1.7 0.6 0.8 0.5 1.6 20.0 0.0\n"
    )
    res = rp.evaluate_tracks(tmp_path)
    assert res["pedestrian_tracks"] == 1 and res["corridor_crossings"] == 1
    rec = res["tracks"][0]
    assert rec["t0"] == 1 and abs(rec["ego_speed_mps"] - 10.0) < 1e-2
    assert abs(rec["free_distance_m"] - 19.1) < 1e-3
    assert rec["would_stop"] is True
