"""
sensor_manager.py - Management of CARLA sensors.

Spawns and manages:
- RGB Camera (main frames for dataset)
- Instance Segmentation Camera (for generating bounding boxes)
- Depth Camera (for calculating depth if needed)

Runs in synchronous mode - data is captured on world.tick().
"""

from __future__ import annotations

import logging
import queue
import weakref
from dataclasses import dataclass, field
from typing import Optional

import carla
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SensorData:
    """Sensor data for a single tick."""
    rgb: Optional[np.ndarray] = None        # (H, W, 3) uint8 BGR
    instance: Optional[np.ndarray] = None   # (H, W, 4) uint8 BGRA (B=Sem, G=ID_hi, R=ID_lo)
    depth: Optional[np.ndarray] = None      # (H, W) float32, meters
    lidar: Optional[np.ndarray] = None      # (N, 4) float32, x, y, z, intensity


class SensorManager:
    """Manages cameras attached to the ego-vehicle."""

    def __init__(
        self,
        world: carla.World,
        ego_vehicle: carla.Actor,
        width: int = 1280,
        height: int = 720,
        fov: float = 90.0,
    ) -> None:
        self.world = world
        self.ego_vehicle = ego_vehicle
        self.width = width
        self.height = height
        self.fov = fov

        self._rgb_sensor: Optional[carla.Actor] = None
        self._inst_sensor: Optional[carla.Actor] = None
        self._depth_sensor: Optional[carla.Actor] = None
        self._lidar_sensor: Optional[carla.Actor] = None

        self._rgb_queue: queue.Queue = queue.Queue(maxsize=1)
        self._inst_queue: queue.Queue = queue.Queue(maxsize=1)
        self._depth_queue: queue.Queue = queue.Queue(maxsize=1)
        self._lidar_queue: queue.Queue = queue.Queue(maxsize=1)

        # Camera projection matrix cache
        self._camera_matrix: Optional[np.ndarray] = None

    # ── Blueprint Configuration ──────────────────────────────────────────────

    def _make_camera_bp(self, sensor_type: str) -> carla.ActorBlueprint:
        bp = self.world.get_blueprint_library().find(sensor_type)
        bp.set_attribute("image_size_x", str(self.width))
        bp.set_attribute("image_size_y", str(self.height))
        bp.set_attribute("fov", str(self.fov))
        return bp

    # ── Sensor Spawning ──────────────────────────────────────────────────────

    def spawn_all(self) -> None:
        """Spawns all three cameras and subscribes to their data streams."""
        # Camera position - on the hood / front of the ego-vehicle
        transform = carla.Transform(
            carla.Location(x=1.5, z=2.4),
            carla.Rotation(pitch=-15.0),
        )

        # RGB Camera
        rgb_bp = self._make_camera_bp("sensor.camera.rgb")
        self._rgb_sensor = self.world.spawn_actor(rgb_bp, transform, attach_to=self.ego_vehicle)
        self._rgb_sensor.listen(lambda img: self._on_rgb(img))

        # Instance Segmentation Camera
        inst_bp = self._make_camera_bp("sensor.camera.instance_segmentation")
        self._inst_sensor = self.world.spawn_actor(inst_bp, transform, attach_to=self.ego_vehicle)
        self._inst_sensor.listen(lambda img: self._on_instance(img))

        # Depth Camera
        depth_bp = self._make_camera_bp("sensor.camera.depth")
        self._depth_sensor = self.world.spawn_actor(depth_bp, transform, attach_to=self.ego_vehicle)
        self._depth_sensor.listen(lambda img: self._on_depth(img))
        
        # LiDAR
        lidar_bp = self.world.get_blueprint_library().find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("channels", "32")
        lidar_bp.set_attribute("range", "50")
        lidar_bp.set_attribute("rotation_frequency", "20")
        lidar_bp.set_attribute("points_per_second", "100000")
        self._lidar_sensor = self.world.spawn_actor(lidar_bp, transform, attach_to=self.ego_vehicle)
        self._lidar_sensor.listen(lambda data: self._on_lidar(data))

        # Build projection matrix
        self._camera_matrix = self._build_camera_matrix()

        logger.info(
            "Sensors spawned: RGB=%d, Inst=%d, Depth=%d, LiDAR=%d",
            self._rgb_sensor.id,
            self._inst_sensor.id,
            self._depth_sensor.id,
            self._lidar_sensor.id,
        )

    # ── Sensor Callbacks ─────────────────────────────────────────────────────

    def _on_rgb(self, image: carla.Image) -> None:
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        bgr = arr[:, :, :3]  # BGRA → BGR
        # Do not block if queue is full (drop old frame)
        try:
            self._rgb_queue.get_nowait()
        except queue.Empty:
            pass
        self._rgb_queue.put_nowait(bgr.copy())

    def _on_instance(self, image: carla.Image) -> None:
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        try:
            self._inst_queue.get_nowait()
        except queue.Empty:
            pass
        self._inst_queue.put_nowait(arr.copy())

    def _on_depth(self, image: carla.Image) -> None:
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).astype(np.float32)
        arr = arr.reshape((image.height, image.width, 4))
        # CARLA encodes depth in RGB: d = (R + G*256 + B*256^2) / (256^3 - 1) * 1000 meters
        depth_m = (arr[:, :, 2] + arr[:, :, 1] * 256 + arr[:, :, 0] * 256 * 256) / (256**3 - 1) * 1000.0
        try:
            self._depth_queue.get_nowait()
        except queue.Empty:
            pass
        self._depth_queue.put_nowait(depth_m.copy())
        
    def _on_lidar(self, data: carla.LidarMeasurement) -> None:
        arr = np.frombuffer(data.raw_data, dtype=np.float32)
        arr = arr.reshape((-1, 4))
        try:
            self._lidar_queue.get_nowait()
        except queue.Empty:
            pass
        self._lidar_queue.put_nowait(arr.copy())

    # ── Data Retrieval ───────────────────────────────────────────────────────

    def get_data(self, timeout: float = 2.0) -> SensorData:
        """Waits for data from all sensors and returns it."""
        data = SensorData()
        try:
            data.rgb = self._rgb_queue.get(timeout=timeout)
            data.instance = self._inst_queue.get(timeout=timeout)
            data.depth = self._depth_queue.get(timeout=timeout)
            data.lidar = self._lidar_queue.get(timeout=timeout)
        except queue.Empty:
            logger.warning("Sensor data wait timeout")
        return data

    # ── Projection Matrix ────────────────────────────────────────────────────

    def _build_camera_matrix(self) -> np.ndarray:
        """Builds the camera intrinsic projection matrix K."""
        import math
        f = self.width / (2.0 * math.tan(math.radians(self.fov) / 2.0))
        cx = self.width / 2.0
        cy = self.height / 2.0
        K = np.array([
            [f,  0, cx],
            [0,  f, cy],
            [0,  0,  1],
        ], dtype=np.float64)
        return K

    @property
    def camera_matrix(self) -> Optional[np.ndarray]:
        return self._camera_matrix

    @property
    def camera_transform(self) -> Optional[carla.Transform]:
        """RGB camera transform in world coordinates."""
        if self._rgb_sensor:
            return self._rgb_sensor.get_transform()
        return None

    # ── Cleanup ──────────────────────────────────────────────────────────────

    def destroy(self) -> None:
        """Destroys all sensors."""
        for sensor in [self._rgb_sensor, self._inst_sensor, self._depth_sensor, self._lidar_sensor]:
            if sensor and sensor.is_alive:
                sensor.stop()
                sensor.destroy()
        self._rgb_sensor = None
        self._inst_sensor = None
        self._depth_sensor = None
        self._lidar_sensor = None
        logger.info("Sensors destroyed")
