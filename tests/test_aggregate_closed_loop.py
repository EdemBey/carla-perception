"""Unit tests for the closed-loop aggregator (no simulator)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import aggregate_closed_loop as agg  # noqa: E402


def _summary(detector: str, seed: int, gap: float, ttc: float = 2.0,
             braked: bool = True, collisions: int = 0) -> dict:
    return {
        "detector": detector,
        "speed": 10.0,
        "weather": "ClearNoon",
        "pedestrian": "standing",
        "fault": "none",
        "seed": seed,
        "min_gap_m": gap,
        "min_ttc_s": ttc,
        "first_detection_gap_m": gap + 5.0,
        "collisions": collisions,
        "braked": braked,
        "near_miss": ttc <= 1.5,
        "outcome": "stopped" if braked else "miss",
    }


def test_seeds_collapse_into_one_row_per_configuration() -> None:
    summaries = [_summary("oracle", 1, 14.0), _summary("oracle", 2, 16.0),
                 _summary("oracle", 3, 15.0)]

    rows = agg.build_rows(summaries)

    assert len(rows) == 1
    assert rows[0]["runs"] == 3
    assert rows[0]["seeds"] == [1, 2, 3]
    assert rows[0]["median_min_gap_m"] == 15.0
    assert rows[0]["min_min_gap_m"] == 14.0


def test_different_detectors_are_separate_rows() -> None:
    rows = agg.build_rows([_summary("oracle", 1, 14.0), _summary("model", 1, 4.0)])

    assert len(rows) == 2
    assert {row["detector"] for row in rows} == {"oracle", "model"}


def test_oracle_minus_model_is_computed_when_both_arms_exist() -> None:
    rows = agg.add_oracle_gap(agg.build_rows([
        _summary("oracle", 1, 14.0), _summary("oracle", 2, 16.0),
        _summary("model", 1, 4.0), _summary("model", 2, 6.0),
    ]))

    by_detector = {row["detector"]: row for row in rows}
    assert by_detector["oracle"]["oracle_minus_model_m"] == 10.0
    assert by_detector["model"]["oracle_minus_model_m"] == 10.0


def test_oracle_minus_model_is_absent_when_one_arm_is_missing() -> None:
    rows = agg.add_oracle_gap(agg.build_rows([_summary("model", 1, 4.0)]))

    assert rows[0]["oracle_minus_model_m"] is None


def test_a_directory_without_summary_is_reported(tmp_path: Path) -> None:
    good = tmp_path / "closed_loop_oracle_1"
    good.mkdir()
    (good / "summary.json").write_text(json.dumps(_summary("oracle", 1, 14.0)))
    broken = tmp_path / "closed_loop_oracle_2"
    broken.mkdir()

    summaries, missing = agg.load_runs(tmp_path)

    assert len(summaries) == 1
    assert missing == ["closed_loop_oracle_2"]


def test_batch_layout_is_read(tmp_path: Path) -> None:
    run = tmp_path / "batch_20261109_120000" / "001_oracle_v10"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(_summary("oracle", 1, 12.0)))

    summaries, missing = agg.load_runs(tmp_path)

    assert len(summaries) == 1
    assert summaries[0]["min_gap_m"] == 12.0
    assert missing == []


def test_markdown_lists_every_row_and_the_gap_column() -> None:
    rows = agg.add_oracle_gap(agg.build_rows([
        _summary("oracle", 1, 14.0), _summary("model", 1, 4.0),
    ]))

    text = agg.build_markdown(rows, ["closed_loop_broken"])

    assert "oracle - model (m)" in text
    assert "| oracle |" in text and "| model |" in text
    assert "closed_loop_broken" in text
