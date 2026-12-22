"""Unit tests for the KITTI zero-shot evaluator (no images, no model)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from evaluate_kitti import (  # noqa: E402
    Z_BANDS,
    average_precision,
    band_name,
    greedy_match,
    in_regions,
    iou,
)


def test_iou_of_identical_boxes_is_one() -> None:
    box = [0.0, 0.0, 10.0, 10.0]
    assert iou(box, box) == 1.0


def test_iou_disjoint_boxes_is_zero() -> None:
    assert iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_dontcare_uses_the_box_centre() -> None:
    regions = [[100.0, 100.0, 200.0, 200.0]]
    assert in_regions([140.0, 140.0, 160.0, 160.0], regions)
    # A box whose centre is outside the region but which overlaps it is a real
    # detection: KITTI ignores detections *in* DontCare, not near it.
    assert not in_regions([80.0, 80.0, 110.0, 110.0], regions)


def test_greedy_match_prefers_higher_confidence() -> None:
    gts = [{"box": [0.0, 0.0, 10.0, 10.0]}]
    dets = [
        ([0.0, 0.0, 10.0, 10.0], 0.4),
        ([0.0, 0.0, 10.0, 10.0], 0.9),   # same box, higher confidence
    ]

    is_tp, matched = greedy_match(dets, gts, 0.5)

    assert is_tp == [False, True]
    assert matched == [0.9]


def test_greedy_match_counts_a_duplicate_as_false_positive() -> None:
    gts = [{"box": [0.0, 0.0, 10.0, 10.0]}]
    dets = [([0.0, 0.0, 10.0, 10.0], 0.9), ([0.0, 0.0, 10.0, 10.0], 0.8)]

    is_tp, _ = greedy_match(dets, gts, 0.5)

    assert sum(is_tp) == 1


def test_greedy_match_empty_detections_leaves_gt_unmatched() -> None:
    gts = [{"box": [0.0, 0.0, 10.0, 10.0]}]
    is_tp, matched = greedy_match([], gts, 0.5)
    assert is_tp == [] and matched == [None]


def test_average_precision_is_one_for_a_perfect_run() -> None:
    assert average_precision([(0.9, True), (0.8, True)], npos=2) == 1.0


def test_average_precision_is_zero_when_everything_is_a_false_positive() -> None:
    assert average_precision([(0.9, False), (0.8, False)], npos=2) == 0.0


def test_average_precision_handles_a_half_detected_set() -> None:
    # One hit at high confidence, one hit at low, two positives total.
    ap = average_precision([(0.9, True), (0.2, True)], npos=2)
    assert ap == 1.0
    ap = average_precision([(0.9, True)], npos=2)
    assert 0.0 < ap < 1.0


def test_average_precision_without_positives_is_undefined() -> None:
    assert average_precision([(0.9, True)], npos=0) is None


def test_band_name_matches_the_kitti_ranges() -> None:
    assert band_name(5.0, Z_BANDS) == "0-12 m"
    assert band_name(12.0, Z_BANDS) == "12-25 m"
    assert band_name(40.0, Z_BANDS) == ">25 m"
