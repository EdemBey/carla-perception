"""Unit tests for the evaluation report assembly (no model, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import evaluate_model as ev  # noqa: E402


def _row(kind: str, name: str, **overrides) -> dict:
    row = {
        "view": name,
        "kind": kind,
        "images": 100,
        "instances": 500,
        "map50": 0.5,
        "map50_95": 0.3,
        "precision": 0.6,
        "recall": 0.55,
    }
    row.update(overrides)
    return row


def test_band_rows_never_keep_map_or_precision() -> None:
    row = ev.sanitize_row(_row(ev.KIND_BAND, "band_0_12"))

    assert row["map50"] is None
    assert row["map50_95"] is None
    assert row["precision"] is None
    assert row["recall"] == 0.55
    assert row["note"] == ev.BAND_NOTE


def test_overall_and_weather_rows_keep_map() -> None:
    for kind in (ev.KIND_OVERALL, ev.KIND_WEATHER):
        row = ev.sanitize_row(_row(kind, "some_view"))
        assert row["map50"] == 0.5
        assert "note" not in row


def test_band_section_contains_no_map_column() -> None:
    rows = [
        ev.sanitize_row(_row(ev.KIND_OVERALL, "train-visible")),
        ev.sanitize_row(_row(ev.KIND_WEATHER, "weather_DenseFog")),
        ev.sanitize_row(_row(ev.KIND_BAND, "band_25_plus")),
    ]

    text = ev.build_markdown(rows, [])
    band_section = text.split("## Per distance band")[1]

    assert "recall" in band_section
    assert "mAP" in band_section          # only inside the explanatory note
    assert "| view | images | GT instances | recall |" in band_section
    assert "map50" not in band_section


def test_missing_views_are_reported_not_dropped() -> None:
    text = ev.build_markdown([], ["weather_*", "band_12_25"])

    assert "missing" in text.lower()
    assert "weather_*" in text
    assert "band_12_25" in text


def test_every_row_shows_instance_counts() -> None:
    rows = [
        ev.sanitize_row(_row(ev.KIND_OVERALL, "train-visible", instances=7169)),
        ev.sanitize_row(_row(ev.KIND_WEATHER, "weather_DenseFog", instances=8440)),
        ev.sanitize_row(_row(ev.KIND_BAND, "band_0_12", instances=8622)),
    ]

    text = ev.build_markdown(rows, [])

    for count in ("7169", "8440", "8622"):
        assert count in text


def test_markdown_formats_metrics_to_four_decimals() -> None:
    text = ev.build_markdown([ev.sanitize_row(_row(ev.KIND_OVERALL, "train-visible"))], [])

    assert "0.5000" in text
    assert "0.3000" in text


def test_per_class_rows_accept_numpy_arrays() -> None:
    """Ultralytics returns numpy arrays; `index or []` raised ValueError on them."""
    import numpy as np

    rows = ev.per_class_rows(
        np.array([0, 1]),
        np.array([0.9, 0.8]),
        np.array([0.6, 0.5]),
        np.array([0.85, 0.75]),
        {0: "pedestrian", 1: "cyclist"},
    )

    assert [row["class"] for row in rows] == ["pedestrian", "cyclist"]
    assert rows[1]["map50_95"] == 0.5


def test_per_class_rows_handle_none_index() -> None:
    assert ev.per_class_rows(None, [], [], None, {}) == []


def test_visible_weather_rows_keep_map() -> None:
    row = ev.sanitize_row(_row(ev.KIND_WEATHER_VISIBLE, "weather_DenseFog_visible"))

    assert row["map50"] == 0.5
    assert "note" not in row


def test_visible_section_is_rendered_separately() -> None:
    rows = [ev.sanitize_row(_row(ev.KIND_WEATHER_VISIBLE,
                                 "weather_DenseFog_visible", map50=0.77))]

    text = ev.build_markdown(rows, [])

    assert "visible ground truth" in text
    assert "weather_DenseFog_visible" in text
    assert "0.7700" in text
    assert "lower bound" in text.lower()


def test_ood_section_is_rendered_with_map() -> None:
    row = ev.sanitize_row(_row(ev.KIND_OOD, "ood", map50=0.61))

    text = ev.build_markdown([row], [])

    assert "Out-of-distribution" in text
    assert "0.6100" in text
    assert row["map50"] == 0.61


def test_evaluation_uses_the_five_project_classes() -> None:
    # Regression guard: CLASS_NAMES was once referenced but never defined,
    # which crashed the real evaluation after the first view.
    assert ev.CLASS_NAMES == {
        0: "pedestrian",
        1: "cyclist",
        2: "car",
        3: "truck",
        4: "motorcycle",
    }


def test_per_class_rows_use_the_five_project_names() -> None:
    rows = ev.per_class_rows(
        index=[0, 2, 4],
        ap50=[0.9, 0.8, 0.7],
        maps=[0.6, 0.5, 0.4],
        recalls=[0.85, 0.75, 0.65],
        class_names={0: "pedestrian", 1: "cyclist", 2: "car",
                     3: "truck", 4: "motorcycle"},
    )

    assert [row["class"] for row in rows] == ["pedestrian", "car", "motorcycle"]
    assert rows[0]["map50"] == 0.9
    assert rows[2]["recall"] == 0.65


def test_per_class_rows_tolerate_missing_arrays() -> None:
    rows = ev.per_class_rows([0], [], [], None, {0: "pedestrian"})

    assert rows == [{"class": "pedestrian", "map50": None,
                     "map50_95": None, "recall": None}]


def test_band_rows_drop_per_class_metrics() -> None:
    row = ev.sanitize_row(_row(ev.KIND_BAND, "band_0_12",
                               per_class=[{"class": "car", "map50": 0.9}]))

    assert row["per_class"] == []


def test_per_class_section_is_rendered_for_the_overall_view() -> None:
    row = ev.sanitize_row(_row(ev.KIND_OVERALL, "train-visible", per_class=[
        {"class": "pedestrian", "map50": 0.91, "map50_95": 0.7, "recall": 0.88},
    ]))

    text = ev.build_markdown([row], [])

    assert "## Per class" in text
    assert "pedestrian" in text
    assert "0.9100" in text
