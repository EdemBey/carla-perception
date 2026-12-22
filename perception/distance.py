"""Monocular distance estimation from bounding-box size.

Uses the pinhole model from the report:

    d = f * H_real / h_bbox

where `f` is the effective focal length in pixels, `H_real` the real height of
the object in metres, and `h_bbox` the box height in pixels. This only works
when the camera is calibrated (see `calibration.py`) and the object's real
height is known per class.
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Default real-world heights, metres. Values are starting points: they must be
# checked against the target robot's own camera and the actual objects.
DEFAULT_HEIGHTS_M: dict[int, float] = {
    0: 1.70,  # pedestrian (adult average)
    1: 1.75,  # cyclist with bicycle
    2: 1.50,  # car
    3: 3.20,  # truck
    4: 1.60,  # motorcycle with rider
}


def focal_from_horizontal_fov(width_px: int, fov_deg: float) -> float:
    """Focal length in pixels from the horizontal field of view."""
    return (width_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


@dataclass
class MonocularDistance:
    """Converts bounding-box heights into metres."""

    focal_px: float
    heights_m: dict[int, float]
    width_px: int = 0
    image_height_px: int = 720
    camera_height_m: float = 2.4
    camera_pitch_deg: float = 0.0
    _warned_classes: set[int] = field(default_factory=set, repr=False)

    @classmethod
    def from_fov(cls, width_px: int, fov_deg: float,
                 heights_m: dict[int, float] | None = None,
                 image_height_px: int = 720,
                 camera_height_m: float = 2.4,
                 camera_pitch_deg: float = 0.0) -> "MonocularDistance":
        return cls(
            focal_px=focal_from_horizontal_fov(width_px, fov_deg),
            heights_m=dict(heights_m or DEFAULT_HEIGHTS_M),
            width_px=width_px,
            image_height_px=image_height_px,
            camera_height_m=camera_height_m,
            camera_pitch_deg=camera_pitch_deg,
        )

    @property
    def blind_zone_m(self) -> float:
        """Nearest ground point visible below the optical axis, in metres.

        The bottom edge of the frame looks ``atan((H/2)/f)`` below the optical
        axis; with the camera pitched down by ``camera_pitch_deg`` that ray
        meets the ground at ``h_cam / tan(half_fov + pitch)``. Anything closer
        has its feet outside the image, so its box height no longer encodes the
        range: the estimate stops falling and then grows as the object comes
        nearer. Level 1280x720 with a 2.4 m camera gives 4.27 m; the closed-loop
        camera (pitch -15 degrees) gives 2.45 m.
        """
        if self.image_height_px <= 0 or self.focal_px <= 0:
            return 0.0
        half_fov = math.atan((self.image_height_px / 2.0) / self.focal_px)
        depression = half_fov + math.radians(self.camera_pitch_deg)
        if depression >= math.pi / 2.0:
            return 0.0
        return self.camera_height_m / math.tan(depression)

    def ground_range_m(self, box) -> float | None:
        """Range from the bottom edge of the box meeting the ground plane.

        Independent of the object's height, so a child is not reported 1.55x
        further away than an adult. Valid only while the feet are in the frame
        and the ground is roughly flat.
        """
        if self.focal_px <= 0 or box.y2 >= self.image_height_px - 1:
            return None
        row_offset = box.y2 - self.image_height_px / 2.0
        depression = (math.atan(row_offset / self.focal_px)
                      + math.radians(self.camera_pitch_deg))
        if depression <= math.radians(1.0):
            return None
        return self.camera_height_m / math.tan(depression)

    def estimate_detail(self, box) -> tuple[float | None, bool]:
        """Range plus a truncation flag.

        ``truncated`` means the box touches the bottom of the frame. The true
        range is then *below* ``blind_zone_m``; the returned distance is that
        boundary, and callers must treat the object as inside the stopping
        standoff rather than as a measured range.

        Otherwise the returned range is the shorter of the height-based and the
        ground-plane estimates: the height prior is wrong for anyone who is not
        1.70 m tall, and the ground plane is wrong on a slope, so taking the
        shorter one keeps the error in the safe direction.
        """
        truncated = box.y2 >= self.image_height_px - 1
        if truncated:
            return self.blind_zone_m, True
        candidates = [value for value in
                      (self.estimate(box.class_id, box.height),
                       self.ground_range_m(box))
                      if value is not None and value > 0.0]
        if not candidates:
            return None, False
        return min(candidates), False

    def lateral_offset_m(self, box, distance_m: float) -> float | None:
        """Lateral offset of the box centre from the optical axis, in metres.

        ``None`` when the image width is unknown: callers must then treat the
        object as if it were in the corridor, which is the conservative choice.
        """
        if self.width_px <= 0 or distance_m <= 0.0:
            return None
        centre_x = (box.x1 + box.x2) / 2.0
        return (centre_x - self.width_px / 2.0) * distance_m / self.focal_px

    def estimate(self, class_id: int, bbox_height_px: float) -> float | None:
        """Returns distance in metres, or None if the box is unusable."""
        if bbox_height_px <= 1.0:
            return None
        real_height = self.heights_m.get(class_id)
        if real_height is None:
            # A missing height almost always means a class-id mismatch, not an
            # object the camera cannot see. Say so once per id instead of
            # silently dropping the detection.
            if class_id not in self._warned_classes:
                self._warned_classes.add(class_id)
                logger.warning(
                    "No real-world height for class_id=%d; detections of this "
                    "class are ignored. Check the detector's class mapping.",
                    class_id,
                )
            return None
        return self.focal_px * real_height / bbox_height_px

    def time_to_collision(self, distance_m: float, relative_speed_mps: float,
                          minimum: float = 0.1) -> float:
        """TTC in seconds; clamps the speed so the result stays finite."""
        return distance_m / max(relative_speed_mps, minimum)
