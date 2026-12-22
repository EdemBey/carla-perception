"""Unit tests for the colour rules on sign and light crops."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.signs import (  # noqa: E402
    GREEN,
    RED,
    UNKNOWN,
    YELLOW,
    colour_fractions,
    crop,
    is_stop_sign,
    light_state,
)
from perception.types import Box  # noqa: E402


def frame_with(colour: tuple[int, int, int], size: int = 200) -> np.ndarray:
    """A BGR frame with a coloured square in the middle."""
    frame = np.full((size, size, 3), 40, dtype=np.uint8)
    frame[60:140, 60:140] = colour
    return frame


BOX = Box(60, 60, 140, 140, 0.9, 0)


def test_crop_is_clipped_to_the_image() -> None:
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    patch = crop(frame, Box(-20, -20, 30, 30, 0.9, 0))
    assert patch.shape[0] > 0 and patch.shape[1] > 0


def test_stop_sign_needs_red() -> None:
    assert is_stop_sign(frame_with((0, 0, 220)), BOX)
    assert not is_stop_sign(frame_with((40, 40, 40)), BOX)


def test_light_states_are_read_from_the_lamp() -> None:
    assert light_state(frame_with((0, 0, 230)), BOX) == RED
    assert light_state(frame_with((0, 200, 0)), BOX) == GREEN
    assert light_state(frame_with((0, 200, 230)), BOX) == YELLOW
    assert light_state(frame_with((40, 40, 40)), BOX) == UNKNOWN


def test_colour_fractions_of_an_empty_patch_are_zero() -> None:
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    fractions = colour_fractions(empty)
    assert fractions[RED] == 0.0
