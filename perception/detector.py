"""Device-independent detector.

One interface, three backends selected by the model file extension:

  .pt      PyTorch          (development, any machine)
  .onnx    ONNX Runtime     (portable, CPU or GPU)
  .engine  TensorRT         (Jetson, fastest)

The class hides ultralytics: the rest of the project only sees
`detect(frame) -> list[Box]`. Swapping the model must not touch the braking
logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .types import Box


# COCO ids as produced by stock YOLO weights -> the five project classes
# (0 pedestrian, 1 cyclist, 2 car, 3 truck, 4 motorcycle). A model trained on
# this project's dataset already emits project ids and needs no mapping, so
# this is opt-in.
COCO_TO_PROJECT: dict[int, int] = {
    0: 0,   # person     -> pedestrian
    1: 1,   # bicycle    -> cyclist
    2: 2,   # car        -> car
    3: 4,   # motorcycle -> motorcycle
    5: 3,   # bus        -> truck
    7: 3,   # truck      -> truck
}


def backend_for(model_path: str | Path) -> str:
    suffix = Path(model_path).suffix.lower()
    if suffix == ".pt":
        return "pytorch"
    if suffix == ".onnx":
        return "onnx"
    if suffix == ".engine":
        return "tensorrt"
    raise ValueError(f"Unsupported model format: {suffix}")


class Detector:
    """YOLO detector with a stable interface across backends."""

    def __init__(
        self,
        model_path: str | Path,
        device: str | int | None = None,
        confidence: float = 0.25,
        iou: float = 0.45,
        image_size: int = 640,
        classes: Iterable[int] | None = None,
        half: bool = False,
        class_map: dict[int, int] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.backend = backend_for(self.model_path)
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.classes = list(classes) if classes is not None else None
        self.half = half
        self.class_map = class_map

        if device is None:
            device = 0

        from ultralytics import YOLO  # imported lazily: keeps the module light

        self._model = YOLO(self.model_path, task="detect")
        self._device = device

    # ── Inference ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[Box]:
        """Runs detection on a BGR image and returns boxes in pixel coordinates."""
        results = self._model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self._device,
            classes=self.classes,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes: list[Box] = []
        for coords, confidence, class_id in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.cls.cpu().numpy().astype(int),
        ):
            if self.class_map is not None:
                mapped = self.class_map.get(int(class_id))
                if mapped is None:
                    continue          # class the project does not model
                class_id = mapped
            boxes.append(
                Box(
                    x1=float(coords[0]),
                    y1=float(coords[1]),
                    x2=float(coords[2]),
                    y2=float(coords[3]),
                    confidence=float(confidence),
                    class_id=int(class_id),
                )
            )
        return boxes

    def __call__(self, frame: np.ndarray) -> list[Box]:
        return self.detect(frame)

    # ── Metadata ─────────────────────────────────────────────────────────────

    @property
    def class_names(self) -> dict[int, str]:
        names = getattr(self._model, "names", {}) or {}
        return {int(key): str(value) for key, value in names.items()}

    def close(self) -> None:
        self._model = None
