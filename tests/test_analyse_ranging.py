"""Unit tests for the range-estimator comparison (no dataset needed)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from analyse_ranging import FINE_RANGES, RANGES, band_of, quantile  # noqa: E402


def test_band_boundaries_are_half_open() -> None:
    assert band_of(0.0) == "0-12 m"
    assert band_of(11.99) == "0-12 m"
    assert band_of(12.0) == "12-25 m"
    assert band_of(25.0) == "25-40 m"
    assert band_of(1000.0) == RANGES[-1][2]


def test_quantile_interpolates() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert quantile(values, 0.0) == 1.0
    assert quantile(values, 1.0) == 4.0
    assert abs(quantile(values, 0.5) - 2.5) < 1e-9


def test_quantile_of_one_value() -> None:
    assert quantile([7.0], 0.9) == 7.0


def test_quantile_of_nothing_is_none() -> None:
    assert quantile([], 0.5) is None


def test_fine_bands_cover_the_optics_table() -> None:
    names = [name for _, _, name in FINE_RANGES]
    assert names == ["2-8 m", "8-15 m", "15-25 m", "25-40 m", "40-80 m", "80+ m"]
    assert all(a[1] == b[0] for a, b in zip(FINE_RANGES, FINE_RANGES[1:]))
