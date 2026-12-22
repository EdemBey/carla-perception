"""Projection-based annotations.

Why this module exists: the instance-segmentation mask does **not** encode
`actor.id` in its G/B channels (verified on 0.9.15: 0 of 107 decoded values
resolved to a real actor). Decoding it produced random boxes on random objects.

This module projects each actor's 3D bounding box into the camera image
instead. That is deterministic, matches the object's real geometry, and does
not depend on the mask encoding.

Occlusion is handled with the depth camera: the depth at the box centre is
compared with the distance to the actor. If something is much closer, the
actor is hidden and the box is dropped.
"""

from __future__ import annotations

import math
from typing import Iterable

import carla
import numpy as np

from .annotation_extractor import BBox2D

# YOLO class ids — five classes used in the report (children are merged into
# pedestrians: CARLA has too few child models to learn a separate class).
CLASS_PEDESTRIAN = 0
CLASS_CYCLIST = 1
CLASS_CAR = 2
CLASS_TRUCK = 3
CLASS_MOTORCYCLE = 4

CYCLIST_IDS = {
    "vehicle.diamondback.century",
    "vehicle.gazelle.omafiets",
    "vehicle.bh.crossbike",
}
MOTORCYCLE_IDS = {
    "vehicle.yamaha.yzf",
    "vehicle.harley-davidson.low_rider",
    "vehicle.vespa.zx125",
    "vehicle.kawasaki.ninja",
}
TRUCK_HINTS = ("truck", "firetruck", "fusorosa", "carlacola", "ambulance", "bus")

OBSTACLE_KEYWORDS = ("cone", "barrier", "trafficcone", "trashcan", "container", "box")


def class_of(actor: carla.Actor) -> int | None:
    """Maps an actor to a YOLO class, or None to ignore it."""
    type_id = actor.type_id

    if type_id.startswith("walker.pedestrian"):
        return CLASS_PEDESTRIAN

    if type_id in CYCLIST_IDS:
        return CLASS_CYCLIST
    if type_id in MOTORCYCLE_IDS:
        return CLASS_MOTORCYCLE

    if type_id.startswith("vehicle."):
        lowered = type_id.lower()
        if any(hint in lowered for hint in TRUCK_HINTS):
            return CLASS_TRUCK
        return CLASS_CAR

    return None


# Parked vehicles are level meshes. They get this actor id in the labels so
# they can be told apart from spawned actors.
PARKED_ACTOR_ID = -2


def parked_vehicle_labels() -> dict:
    """CityObjectLabel -> YOLO class for vehicles that are part of the map.

    Bicycles are left out: a parked bicycle is not a cyclist.
    """
    return {
        carla.CityObjectLabel.Car: 2,
        carla.CityObjectLabel.Truck: 3,
        carla.CityObjectLabel.Bus: 3,
        carla.CityObjectLabel.Motorcycle: 4,
    }


def box_iou(a, b) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0.0 or height <= 0.0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def duplicates_box(box, class_id: int, existing, threshold: float = 0.5) -> bool:
    """Does `box` repeat a box of the same class already in `existing`?"""
    return any(other.class_id == class_id
               and box_iou(box, (other.x_min, other.y_min, other.x_max, other.y_max)) >= threshold
               for other in existing)


class ProjectionAnnotator:
    """Builds 2D boxes by projecting 3D bounding boxes through the camera."""

    def __init__(
        self,
        world: carla.World,
        width: int,
        height: int,
        fov: float,
        min_area: float = 100.0,
        occlusion_margin: float = 2.0,
        classes: Iterable[int] | None = None,
        min_area_by_class: dict[int, float] | None = None,
    ) -> None:
        self.world = world
        self.width = width
        self.height = height
        self.fov = fov
        self.min_area = min_area
        self.min_area_by_class = min_area_by_class or {}
        self.occlusion_margin = occlusion_margin
        self.classes = set(classes) if classes is not None else None

        focal = width / (2.0 * math.tan(math.radians(fov) / 2.0))
        self._focal = focal
        self._cx = width / 2.0
        self._cy = height / 2.0

    # ── Geometry ─────────────────────────────────────────────────────────────

    def _project_point(self, inverse, point) -> tuple[float, float] | None:
        x = inverse[0][0] * point.x + inverse[0][1] * point.y + inverse[0][2] * point.z + inverse[0][3]
        y = inverse[1][0] * point.x + inverse[1][1] * point.y + inverse[1][2] * point.z + inverse[1][3]
        z = inverse[2][0] * point.x + inverse[2][1] * point.y + inverse[2][2] * point.z + inverse[2][3]
        if x <= 0.1:
            return None
        return (self._focal * (y / x) + self._cx, self._focal * (-z / x) + self._cy)

    def project(self, actor: carla.Actor, camera: carla.Sensor) -> tuple[float, float, float, float] | None:
        """Projects an actor's 3D box; returns a clipped pixel box or None."""
        try:
            world_vertices = actor.bounding_box.get_world_vertices(actor.get_transform())
        except RuntimeError:
            return None
        return self._project_vertices(world_vertices, camera)

    def project_actor(self, actor, camera: carla.Sensor) -> BBox2D | None:
        """Project one actor's 3D box without the annotation filters.

        ``extract`` drops boxes below the minimum area or behind an occluder,
        which is right for ground truth and wrong for the question "did the
        detector fire on this particular pedestrian?": a walker too small to
        annotate can still be the one the detector must see.
        """
        class_id = class_of(actor)
        if class_id is None:
            return None
        try:
            world_vertices = actor.bounding_box.get_world_vertices(
                actor.get_transform())
        except RuntimeError:
            return None
        box = self._project_vertices(world_vertices, camera)
        if box is None:
            return None
        x1, y1, x2, y2 = box
        return BBox2D(x1, y1, x2, y2, class_id, actor.id)

    def project_actor_raw(self, actor, camera: carla.Sensor
                          ) -> tuple[float, float, float, float] | None:
        """Project an actor that is not one of the five road-user classes.

        ``project_actor`` returns None for a traffic light because ``class_of``
        has no label for it; the sign/light collector still needs its box.
        """
        try:
            world_vertices = actor.bounding_box.get_world_vertices(
                actor.get_transform())
        except RuntimeError:
            return None
        return self._project_vertices(world_vertices, camera)

    def project_level_bbox(self, bounding_box: carla.BoundingBox,
                           camera: carla.Sensor) -> tuple[float, float, float, float] | None:
        """Projects a level bounding box (already in world coordinates).

        Level boxes carry world-space location and rotation, so the transform
        passed to get_world_vertices must be the identity.
        """
        try:
            world_vertices = bounding_box.get_world_vertices(carla.Transform())
        except RuntimeError:
            return None
        return self._project_vertices(world_vertices, camera)

    def _project_vertices(self, world_vertices, camera: carla.Sensor):
        inverse = camera.get_transform().get_inverse_matrix()

        us: list[float] = []
        vs: list[float] = []
        for vertex in world_vertices:
            projected = self._project_point(inverse, vertex)
            if projected is None:
                continue
            us.append(projected[0])
            vs.append(projected[1])

        if not us:
            return None

        x1 = max(0.0, min(us))
        y1 = max(0.0, min(vs))
        x2 = min(float(self.width), max(us))
        y2 = min(float(self.height), max(vs))

        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    # ── Occlusion ────────────────────────────────────────────────────────────

    def near_depth(self, world_vertices, camera: carla.Sensor) -> float:
        """Depth of the box's nearest corner along the camera axis.

        The depth camera reports planar depth (distance along the optical
        axis), not range. Comparing it with the straight-line distance to a
        corner made every object off the axis by an angle theta look occluded
        once d * (1 - cos theta) exceeded the margin, so at the edge of a 90
        degree view unoccluded objects beyond about 7 m were dropped.
        """
        inverse = camera.get_transform().get_inverse_matrix()
        depths = [inverse[0][0] * v.x + inverse[0][1] * v.y + inverse[0][2] * v.z
                  + inverse[0][3] for v in world_vertices]
        return max(min(depths), 0.0)

    def _is_occluded(self, box: tuple[float, float, float, float], near_distance: float,
                     depth: np.ndarray) -> bool:
        x1, y1, x2, y2 = box
        cx = int(min(max((x1 + x2) / 2.0, 0), self.width - 1))
        cy = int(min(max((y1 + y2) / 2.0, 0), self.height - 1))

        # Median depth in a small window around the centre, to survive edges.
        half = 3
        window = depth[max(0, cy - half):min(self.height, cy + half + 1),
                       max(0, cx - half):min(self.width, cx + half + 1)]
        if window.size == 0:
            return False

        measured = float(np.median(window))
        if not math.isfinite(measured) or measured <= 0.0:
            return False

        # The depth sensor sees the first surface. Compare with the nearest
        # point of the 3D box, not its centre: the front face of a car is
        # closer than the actor origin by more than a metre. Both numbers are
        # planar depth (see near_depth).
        return measured < near_distance - self.occlusion_margin

    # ── Public API ───────────────────────────────────────────────────────────

    def extract(
        self,
        camera: carla.Sensor,
        ego_id: int | None = None,
        depth: np.ndarray | None = None,
        level_labels: dict[int, int] | None = None,
        parked_labels: dict[int, int] | None = None,
    ) -> list[BBox2D]:
        """Returns 2D boxes for every visible actor of the configured classes.

        `level_labels` maps a carla.CityObjectLabel to a YOLO class id and adds
        static level geometry (traffic lights, signs) to the result.

        `parked_labels` does the same for vehicles that are part of the map
        (parked cars are level meshes, not actors, and were never annotated).
        Unlike signs they go through the size and occlusion filters, and a box
        that duplicates an actor box of the same class is skipped.
        """
        boxes: list[BBox2D] = []

        for actor in self.world.get_actors():
            if ego_id is not None and actor.id == ego_id:
                continue

            class_id = class_of(actor)
            if class_id is None:
                continue
            if self.classes is not None and class_id not in self.classes:
                continue

            try:
                world_vertices = actor.bounding_box.get_world_vertices(actor.get_transform())
            except RuntimeError:
                continue

            box = self._project_vertices(world_vertices, camera)
            if box is None:
                continue

            x1, y1, x2, y2 = box
            area = (x2 - x1) * (y2 - y1)
            if area < self.min_area_by_class.get(class_id, self.min_area):
                continue

            if depth is not None:
                if self._is_occluded(box, self.near_depth(world_vertices, camera), depth):
                    continue

            boxes.append(BBox2D(x1, y1, x2, y2, class_id, actor.id))

        if parked_labels:
            actor_boxes = list(boxes)
            for label, class_id in parked_labels.items():
                if self.classes is not None and class_id not in self.classes:
                    continue
                for bounding_box in self.world.get_level_bbs(label):
                    try:
                        world_vertices = bounding_box.get_world_vertices(carla.Transform())
                    except RuntimeError:
                        continue
                    box = self._project_vertices(world_vertices, camera)
                    if box is None:
                        continue
                    x1, y1, x2, y2 = box
                    if (x2 - x1) * (y2 - y1) < self.min_area_by_class.get(class_id, self.min_area):
                        continue
                    if depth is not None and self._is_occluded(
                            box, self.near_depth(world_vertices, camera), depth):
                        continue
                    if duplicates_box(box, class_id, actor_boxes):
                        continue
                    boxes.append(BBox2D(x1, y1, x2, y2, class_id, PARKED_ACTOR_ID))

        if level_labels:
            for label, class_id in level_labels.items():
                if self.classes is not None and class_id not in self.classes:
                    continue
                for bounding_box in self.world.get_level_bbs(label):
                    box = self.project_level_bbox(bounding_box, camera)
                    if box is None:
                        continue
                    x1, y1, x2, y2 = box
                    if (x2 - x1) * (y2 - y1) < self.min_area:
                        continue
                    boxes.append(BBox2D(x1, y1, x2, y2, class_id, -1))

        return boxes
