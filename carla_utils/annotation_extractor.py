"""
annotation_extractor.py - Extract YOLO annotations from CARLA.

Algorithm (Instance Segmentation):
1. Receive instance_segmentation mask (H, W, 4), where R+G store actor.id
2. Find unique actor.id in the frame
3. Get actor type (pedestrian, vehicle, obstacle)
4. Find the exact x_min, y_min, x_max, y_max from the specific actor's mask
5. Output annotations in YOLO format: class cx cy w h (normalized)

Classes:
    0 = pedestrian  (walker.*)
    1 = vehicle     (vehicle.*)
    2 = obstacle    (static.prop.*)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import carla
import numpy as np

logger = logging.getLogger(__name__)

# YOLO class IDs
CLASS_PEDESTRIAN = 0
CLASS_VEHICLE = 1
CLASS_OBSTACLE = 2
CLASS_TRAFFIC_LIGHT = 3
CLASS_STOP_SIGN = 4


@dataclass
class BBox2D:
    """2D bounding box in pixel coordinates."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    class_id: int
    actor_id: int

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_yolo(self, img_w: int, img_h: int) -> tuple[int, float, float, float, float]:
        """Converts to YOLO format: class cx cy w h (normalized)."""
        cx = (self.x_min + self.x_max) / 2.0 / img_w
        cy = (self.y_min + self.y_max) / 2.0 / img_h
        w = self.width / img_w
        h = self.height / img_h
        return (self.class_id, cx, cy, w, h)


class AnnotationExtractor:
    """Extracts YOLO annotations from Instance Segmentation masks."""

    def __init__(
        self,
        world: carla.World,
        img_width: int,
        img_height: int,
        min_bbox_area: float = 400.0,
        camera_matrix: Optional[np.ndarray] = None,
        camera_transform: Optional[carla.Transform] = None,
    ) -> None:
        self.world = world
        self.img_width = img_width
        self.img_height = img_height
        self.min_bbox_area = min_bbox_area
        self.camera_matrix = camera_matrix
        self.camera_transform = camera_transform

    # ── Main Extraction Method ───────────────────────────────────────────────

    def extract(
        self,
        instance_map: np.ndarray,
        ego_id: Optional[int] = None,
    ) -> list[BBox2D]:
        """
        Extracts bounding boxes of all visible objects using the instance mask.

        Args:
            instance_map: BGRA mask (H, W, 4) from Instance Segmentation Camera.
            ego_id: Ego-vehicle ID to exclude from annotations.

        Returns:
            List of BBox2D objects in pixel coordinates.
        """
        # instance_map is BGRA (0=B, 1=G, 2=R, 3=A)
        # CARLA: R = Semantic, G = Upper ID, B = Lower ID
        id_high = instance_map[:, :, 1].astype(np.uint32)
        id_low = instance_map[:, :, 0].astype(np.uint32)
        actor_ids_map = (id_high << 8) | id_low

        unique_ids = np.unique(actor_ids_map)
        bboxes: list[BBox2D] = []

        for act_id in unique_ids:
            if act_id == 0 or (ego_id and act_id == ego_id):
                continue

            actor = self.world.get_actor(int(act_id))
            if actor is None:
                continue

            class_id = self._get_class_id(actor)
            if class_id is None:
                continue

            # Find coordinates of all pixels belonging to this actor
            mask = (actor_ids_map == act_id)
            y_indices, x_indices = np.where(mask)
            
            if len(x_indices) == 0:
                continue
                
            visible_pixels = len(x_indices)
            
            x_min, x_max = float(x_indices.min()), float(x_indices.max())
            y_min, y_max = float(y_indices.min()), float(y_indices.max())

            bbox = BBox2D(x_min, y_min, x_max, y_max, class_id, int(act_id))
            
            # Filter by minimum area
            if bbox.area < self.min_bbox_area:
                continue

            # Occlusion Culling
            if self.camera_matrix is not None and self.camera_transform is not None:
                if hasattr(actor, "bounding_box"):
                    projected_area = self._get_projected_area(actor)
                    if projected_area > 0:
                        visibility_ratio = visible_pixels / projected_area
                        if visibility_ratio < 0.2:
                            logger.debug("Occluded %s %d (vis=%.2f)", CLASS_NAMES.get(class_id, ""), act_id, visibility_ratio)
                            continue

            bboxes.append(bbox)

        return bboxes

    # ── Actor Classification ─────────────────────────────────────────────────

    def _get_class_id(self, actor: carla.Actor) -> Optional[int]:
        """Returns YOLO class_id or None if the actor is ignored."""
        type_id = actor.type_id

        if type_id.startswith("walker.pedestrian"):
            return CLASS_PEDESTRIAN

        if type_id.startswith("vehicle."):
            return CLASS_VEHICLE

        # Static obstacles: cones, barriers, bins
        if type_id.startswith("static.prop."):
            obstacle_keywords = ["cone", "barrier", "trafficcone", "trashcan", "container", "box"]
            if any(kw in type_id for kw in obstacle_keywords):
                return CLASS_OBSTACLE

        if type_id.startswith("traffic.traffic_light"):
            return CLASS_TRAFFIC_LIGHT

        if type_id.startswith("traffic.stop"):
            return CLASS_STOP_SIGN

        return None

    # ── Projection Helper ────────────────────────────────────────────────────

    def _get_projected_area(self, actor: carla.Actor) -> float:
        """Projects 3D bounding box to 2D and returns its area."""
        world_verts = actor.bounding_box.get_world_vertices(actor.get_transform())
        w2c = self.camera_transform.get_inverse_matrix()
        
        min_u, max_u = self.img_width, 0.0
        min_v, max_v = self.img_height, 0.0
        valid = False

        for world_loc in world_verts:
            # Transform world -> camera (4x4 matrix multiply)
            x = w2c[0][0]*world_loc.x + w2c[0][1]*world_loc.y + w2c[0][2]*world_loc.z + w2c[0][3]
            y = w2c[1][0]*world_loc.x + w2c[1][1]*world_loc.y + w2c[1][2]*world_loc.z + w2c[1][3]
            z = w2c[2][0]*world_loc.x + w2c[2][1]*world_loc.y + w2c[2][2]*world_loc.z + w2c[2][3]

            if x > 0: # CARLA x is forward (depth)
                # Convert CARLA camera coords to Standard camera coords
                cam_x = y
                cam_y = -z
                cam_z = x
                
                # Project
                u = (self.camera_matrix[0,0] * cam_x + self.camera_matrix[0,2] * cam_z) / cam_z
                v_y = (self.camera_matrix[1,1] * cam_y + self.camera_matrix[1,2] * cam_z) / cam_z
                
                min_u = min(min_u, u)
                max_u = max(max_u, u)
                min_v = min(min_v, v_y)
                max_v = max(max_v, v_y)
                valid = True

        if valid:
            return max(0.0, (max_u - min_u) * (max_v - min_v))
        return 0.0
