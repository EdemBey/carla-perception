"""Classify a detected sign/light crop by colour.

The detector is trained on two classes, ``traffic_sign`` and ``traffic_light``;
it does not know which sign is a stop sign and it does not read the light. Both
are decided here from the pixels, which is cheap, inspectable and enough for
the rule layer. This is deliberately not a second neural network: the report can
describe exactly what the rule does, and a red octagon is a red octagon.

Frames are BGR (CARLA's raw camera buffer).
"""

from __future__ import annotations

import numpy as np

from perception.types import Box

RED = "red"
YELLOW = "yellow"
GREEN = "green"
UNKNOWN = "unknown"


def crop(frame: np.ndarray, box: Box, padding: float = 0.15) -> np.ndarray:
    """Crop a detection with a small margin, clipped to the image."""
    height, width = frame.shape[:2]
    box_width = box.x2 - box.x1
    box_height = box.y2 - box.y1
    x1 = int(max(0.0, box.x1 - padding * box_width))
    x2 = int(min(float(width), box.x2 + padding * box_width))
    y1 = int(max(0.0, box.y1 - padding * box_height))
    y2 = int(min(float(height), box.y2 + padding * box_height))
    if x2 <= x1 or y2 <= y1:
        return frame[0:0, 0:0]
    return frame[y1:y2, x1:x2]


def colour_fractions(patch: np.ndarray) -> dict[str, float]:
    """Fraction of pixels that read as red, yellow or green."""
    if patch.size == 0:
        return {RED: 0.0, YELLOW: 0.0, GREEN: 0.0}
    blue = patch[:, :, 0].astype(np.int16)
    green = patch[:, :, 1].astype(np.int16)
    red = patch[:, :, 2].astype(np.int16)
    total = float(patch.shape[0] * patch.shape[1])
    red_mask = (red > 110) & (red > 1.5 * green) & (red > 1.5 * blue)
    green_mask = (green > 100) & (green > 1.4 * red) & (green > 1.4 * blue)
    yellow_mask = ((red > 140) & (green > 110) & (blue < 90)
                   & (np.abs(red - green) < 80))
    return {
        RED: float(red_mask.sum()) / total,
        YELLOW: float(yellow_mask.sum()) / total,
        GREEN: float(green_mask.sum()) / total,
    }


def is_stop_sign(frame: np.ndarray, box: Box,
                 threshold: float = 0.08) -> bool:
    """A stop sign is a red octagon: enough red pixels inside the box."""
    fractions = colour_fractions(crop(frame, box))
    return fractions[RED] >= threshold


def light_state(frame: np.ndarray, box: Box,
                threshold: float = 0.04) -> str:
    """Red, yellow, green, or unknown, from the lamp colour in the crop."""
    fractions = colour_fractions(crop(frame, box))
    colour = max(fractions, key=fractions.get)
    if fractions[colour] < threshold:
        return UNKNOWN
    return colour
