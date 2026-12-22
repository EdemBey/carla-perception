"""Camera calibration from checkerboard images.

Produces the intrinsic matrix and distortion coefficients needed by the distance
estimator. Without calibration the pinhole formula returns metres that are wrong
by tens of percent, which is exactly the failure mode the report warns about.

Usage (on the machine that has the images):
    python scripts/calibrate_camera.py --images calib/ --pattern 9x6 --square 0.025
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class CalibrationResult:
    camera_matrix: np.ndarray
    distortion: np.ndarray
    image_size: tuple[int, int]
    rms_error: float
    images_used: int

    def to_dict(self) -> dict:
        return {
            "camera_matrix": self.camera_matrix.tolist(),
            "distortion": self.distortion.tolist(),
            "image_size": list(self.image_size),
            "rms_error": self.rms_error,
            "images_used": self.images_used,
            "focal_px": float(self.camera_matrix[0, 0]),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


def calibrate(images: list[Path], pattern: tuple[int, int] = (9, 6),
              square_size_m: float = 0.025) -> CalibrationResult:
    """Runs a standard checkerboard calibration."""
    columns, rows = pattern
    object_points = np.zeros((columns * rows, 3), np.float32)
    object_points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_m

    world_points = []
    image_points = []
    image_size = None

    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(gray, (columns, rows), None)
        if not found:
            continue

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        world_points.append(object_points)
        image_points.append(refined)

    if not image_points or image_size is None:
        raise RuntimeError("No checkerboard found in the supplied images")

    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        world_points, image_points, image_size, None, None
    )

    return CalibrationResult(
        camera_matrix=matrix,
        distortion=distortion,
        image_size=image_size,
        rms_error=float(rms),
        images_used=len(image_points),
    )


def load(path: str | Path) -> CalibrationResult:
    payload = json.loads(Path(path).read_text())
    return CalibrationResult(
        camera_matrix=np.array(payload["camera_matrix"], dtype=np.float64),
        distortion=np.array(payload["distortion"], dtype=np.float64),
        image_size=tuple(payload["image_size"]),
        rms_error=float(payload["rms_error"]),
        images_used=int(payload["images_used"]),
    )
