"""Calibrate a camera from checkerboard images.

Usage:
    python scripts/calibrate_camera.py --images calib/ --pattern 9x6 --square 0.025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.calibration import calibrate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Checkerboard camera calibration")
    parser.add_argument("--images", required=True, help="Folder with checkerboard images")
    parser.add_argument("--pattern", default="9x6", help="Inner corners, e.g. 9x6")
    parser.add_argument("--square", type=float, default=0.025, help="Square size in metres")
    parser.add_argument("--out", default="calibration.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    columns, rows = (int(value) for value in args.pattern.lower().split("x"))
    folder = Path(args.images)
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".png"))
    if not paths:
        print(f"no images in {folder}")
        return 1

    print(f"calibrating from {len(paths)} images, pattern {columns}x{rows}, "
          f"square {args.square} m")

    result = calibrate(paths, (columns, rows), args.square)
    result.save(args.out)

    print(f"images used: {result.images_used}/{len(paths)}")
    print(f"rms reprojection error: {result.rms_error:.3f} px")
    print(f"focal length: {result.camera_matrix[0, 0]:.1f} px")
    print(f"principal point: ({result.camera_matrix[0, 2]:.1f}, "
          f"{result.camera_matrix[1, 2]:.1f})")
    print(f"saved: {args.out}")

    if result.rms_error > 1.0:
        print("warning: rms above 1 px, the calibration is poor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
