"""Tests for the annotation pipeline.

The annotation extractor is the part of this project that can be verified without a
simulator: given an instance-segmentation mask and a set of actors, it must produce the
right boxes and the right class ids. The `carla` module is stubbed so the tests run on a
plain CI runner with only numpy installed.
"""

from __future__ import annotations

import sys
import types
import unittest
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The module imports carla for type annotations only (from __future__ import annotations),
# so an empty stub is enough to import it outside a CARLA installation. The module is
# loaded by path so that carla_utils/__init__.py (which needs a live simulator) is skipped.
try:
    import carla  # noqa: F401  # the real client, when installed, must win over the stub
except ImportError:
    sys.modules["carla"] = types.ModuleType("carla")

_MODULE_PATH = Path(__file__).resolve().parent.parent / "carla_utils" / "annotation_extractor.py"
_spec = importlib.util.spec_from_file_location("annotation_extractor_under_test", _MODULE_PATH)
assert _spec and _spec.loader
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(_module)

CLASS_OBSTACLE = _module.CLASS_OBSTACLE
CLASS_PEDESTRIAN = _module.CLASS_PEDESTRIAN
CLASS_STOP_SIGN = _module.CLASS_STOP_SIGN
CLASS_TRAFFIC_LIGHT = _module.CLASS_TRAFFIC_LIGHT
CLASS_VEHICLE = _module.CLASS_VEHICLE
AnnotationExtractor = _module.AnnotationExtractor
BBox2D = _module.BBox2D

IMG_W, IMG_H = 100, 80


def _actor(type_id: str) -> SimpleNamespace:
    return SimpleNamespace(type_id=type_id)


class FakeWorld:
    """Minimal stand-in for carla.World."""

    def __init__(self, actors: dict[int, object | None]) -> None:
        self._actors = actors

    def get_actor(self, actor_id: int):
        return self._actors.get(actor_id)


def _mask_with(blocks: dict[int, tuple[int, int, int, int]]) -> np.ndarray:
    """Build a BGRA instance mask. CARLA stores the actor id as G<<8 | B."""
    mask = np.zeros((IMG_H, IMG_W, 4), dtype=np.uint8)
    for actor_id, (y0, y1, x0, x1) in blocks.items():
        mask[y0:y1, x0:x1, 0] = actor_id & 0xFF  # B = low byte
        mask[y0:y1, x0:x1, 1] = actor_id >> 8    # G = high byte
    return mask


class BBoxTests(unittest.TestCase):
    def test_to_yolo_normalisation(self) -> None:
        bbox = BBox2D(10.0, 5.0, 30.0, 25.0, class_id=CLASS_VEHICLE, actor_id=1)
        cls, cx, cy, w, h = bbox.to_yolo(IMG_W, IMG_H)
        self.assertEqual(cls, CLASS_VEHICLE)
        self.assertAlmostEqual(cx, 0.20, places=6)
        self.assertAlmostEqual(cy, 0.1875, places=6)
        self.assertAlmostEqual(w, 0.20, places=6)
        self.assertAlmostEqual(h, 0.25, places=6)

    def test_area_and_size(self) -> None:
        bbox = BBox2D(0.0, 0.0, 10.0, 4.0, class_id=CLASS_VEHICLE, actor_id=1)
        self.assertEqual(bbox.width, 10.0)
        self.assertEqual(bbox.height, 4.0)
        self.assertEqual(bbox.area, 40.0)


class ClassMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = AnnotationExtractor(world=None, img_width=IMG_W, img_height=IMG_H)

    def test_known_actor_types(self) -> None:
        cases = {
            "walker.pedestrian.0001": CLASS_PEDESTRIAN,
            "vehicle.tesla.model3": CLASS_VEHICLE,
            "static.prop.trafficcone01": CLASS_OBSTACLE,
            "static.prop.streetbarrier": CLASS_OBSTACLE,
            "traffic.traffic_light": CLASS_TRAFFIC_LIGHT,
            "traffic.stop": CLASS_STOP_SIGN,
        }
        for type_id, expected in cases.items():
            with self.subTest(type_id=type_id):
                self.assertEqual(self.extractor._get_class_id(_actor(type_id)), expected)

    def test_unknown_actor_types_are_ignored(self) -> None:
        for type_id in ("static.prop.vendingmachine", "sensor.camera.rgb", "spectator"):
            with self.subTest(type_id=type_id):
                self.assertIsNone(self.extractor._get_class_id(_actor(type_id)))


class ExtractTests(unittest.TestCase):
    def _extractor(self, actors: dict[int, object | None], **kwargs) -> AnnotationExtractor:
        return AnnotationExtractor(
            world=FakeWorld(actors), img_width=IMG_W, img_height=IMG_H, **kwargs
        )

    def test_decodes_actor_id_from_two_bytes(self) -> None:
        # 300 = 0b1_0010_1100 -> high byte 1, low byte 44
        mask = _mask_with({300: (10, 30, 20, 50)})
        extractor = self._extractor({300: _actor("vehicle.audi.a2")}, min_bbox_area=1)
        boxes = extractor.extract(mask)

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].actor_id, 300)
        self.assertEqual(boxes[0].class_id, CLASS_VEHICLE)
        self.assertEqual((boxes[0].x_min, boxes[0].x_max), (20.0, 49.0))
        self.assertEqual((boxes[0].y_min, boxes[0].y_max), (10.0, 29.0))

    def test_background_is_ignored(self) -> None:
        mask = _mask_with({0: (0, 40, 0, 40)})
        extractor = self._extractor({0: _actor("vehicle.audi.a2")}, min_bbox_area=1)
        self.assertEqual(extractor.extract(mask), [])

    def test_ego_vehicle_is_excluded(self) -> None:
        mask = _mask_with({300: (10, 30, 20, 50), 301: (50, 70, 20, 50)})
        actors = {300: _actor("vehicle.audi.a2"), 301: _actor("vehicle.tesla.model3")}
        extractor = self._extractor(actors, min_bbox_area=1)

        self.assertEqual([b.actor_id for b in extractor.extract(mask)], [300, 301])
        self.assertEqual([b.actor_id for b in extractor.extract(mask, ego_id=300)], [301])

    def test_small_boxes_are_filtered(self) -> None:
        mask = _mask_with({300: (10, 12, 20, 22)})  # 9x9 px = 81
        extractor = self._extractor({300: _actor("vehicle.audi.a2")}, min_bbox_area=400)
        self.assertEqual(extractor.extract(mask), [])

    def test_missing_actor_is_skipped(self) -> None:
        mask = _mask_with({300: (10, 30, 20, 50)})
        extractor = self._extractor({}, min_bbox_area=1)
        self.assertEqual(extractor.extract(mask), [])

    def test_unknown_class_is_skipped(self) -> None:
        mask = _mask_with({300: (10, 30, 20, 50)})
        extractor = self._extractor({300: _actor("sensor.camera.rgb")}, min_bbox_area=1)
        self.assertEqual(extractor.extract(mask), [])


if __name__ == "__main__":
    unittest.main()
