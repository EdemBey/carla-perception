"""Write traffic-sign and traffic-light labels beside a collected frame.

Why this exists
---------------
The main dataset annotates five road-user classes. Traffic signs and lights are
*level* geometry: the signs have no type in the CARLA level bounding boxes, and
the lights are actors whose state is only available live. Collecting them in the
same pass is the cheap way to get labels: no manual annotation and no second
drive.

What is and is not labelled
---------------------------
* ``traffic_sign`` (0): every sign in ``CityObjectLabel.TrafficSigns``. CARLA
  does not say which sign is a stop sign; the rule layer decides that from the
  crop (a red octagon), and the report must say so.
* ``traffic_light`` (1): every light actor, with its state (Red/Yellow/Green/Off)
  written to ``meta.jsonl`` for the rule layer and for evaluation.

Occlusion uses the same depth test as the main annotator, so a sign behind a
building does not enter the labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import carla

SIGN_CLASS = 0
LIGHT_CLASS = 1


def yolo_line(class_id: int, box: tuple[float, float, float, float],
              width: int, height: int) -> str | None:
    """Normalised YOLO line, clipped to the image; None if it has no area."""
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(width), float(x1)))
    x2 = max(0.0, min(float(width), float(x2)))
    y1 = max(0.0, min(float(height), float(y1)))
    y2 = max(0.0, min(float(height), float(y2)))
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    if box_width <= 0.0 or box_height <= 0.0:
        return None
    centre_x = ((x1 + x2) / 2.0) / width
    centre_y = ((y1 + y2) / 2.0) / height
    return (f"{class_id} {centre_x:.6f} {centre_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}")


class SignWriter:
    """One per episode: the world and the annotator change with the map."""

    def __init__(self, root: str | Path, annotator, world: carla.World,
                 width: int, height: int) -> None:
        self.root = Path(root)
        (self.root / "labels").mkdir(parents=True, exist_ok=True)
        self.annotator = annotator
        self.world = world
        self.width = width
        self.height = height
        self.handle = (self.root / "meta.jsonl").open("a")
        self.light_actors = list(
            world.get_actors().filter("traffic.traffic_light*"))

    def write(self, stem: str, camera: carla.Sensor,
              depth) -> None:
        lines: list[str] = []
        record = {"stem": stem, "lights": [], "signs": []}
        camera_location = camera.get_transform().location

        for light in self.light_actors:
            pixel_box = self.annotator.project_actor_raw(light, camera)
            if pixel_box is None:
                continue
            vertices = light.bounding_box.get_world_vertices(
                light.get_transform())
            near = min(camera_location.distance(v) for v in vertices)
            if depth is not None and self.annotator._is_occluded(
                    pixel_box, near, depth):
                continue
            line = yolo_line(LIGHT_CLASS, pixel_box, self.width, self.height)
            if line is None:
                continue
            lines.append(line)
            record["lights"].append({
                "box": [round(value, 1) for value in pixel_box],
                "state": light.get_state().name,
                "distance_m": round(near, 1),
            })

        for bounding_box in self.world.get_level_bbs(
                carla.CityObjectLabel.TrafficSigns):
            pixel_box = self.annotator.project_level_bbox(bounding_box, camera)
            if pixel_box is None:
                continue
            vertices = bounding_box.get_world_vertices(carla.Transform())
            near = min(camera_location.distance(v) for v in vertices)
            if depth is not None and self.annotator._is_occluded(
                    pixel_box, near, depth):
                continue
            line = yolo_line(SIGN_CLASS, pixel_box, self.width, self.height)
            if line is None:
                continue
            lines.append(line)
            record["signs"].append({
                "box": [round(value, 1) for value in pixel_box],
                "distance_m": round(near, 1),
            })

        (self.root / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        self.handle.write(json.dumps(record) + "\n")

    def close(self) -> None:
        self.handle.close()
