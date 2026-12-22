"""Benchmark a model: latency and throughput on the current device.

Run on the target hardware (Jetson) to decide whether the detector fits the
control loop. Prints mean, median and p95 latency plus FPS.

Usage:
    python scripts/benchmark_model.py --model models/best.onnx --images 200
    python scripts/benchmark_model.py --model models/best.engine --device 0
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.detector import Detector  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a YOLO model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", default=None, help="Folder with frames")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_frame(folder: str | None) -> np.ndarray:
    if folder:
        paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".jpg", ".png"))
        if paths:
            frame = cv2.imread(str(paths[0]))
            if frame is not None:
                return frame
    return np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"model not found: {model_path}")
        return 1

    detector = Detector(model_path, device=args.device, image_size=args.imgsz)
    frame = load_frame(args.images)

    print(f"model: {model_path} (backend: {detector.backend})")
    print(f"input: {frame.shape[1]}x{frame.shape[0]}, imgsz={args.imgsz}")

    for _ in range(args.warmup):
        detector.detect(frame)

    latencies = []
    for _ in range(args.runs):
        started = time.perf_counter()
        detector.detect(frame)
        latencies.append((time.perf_counter() - started) * 1000.0)

    latencies.sort()
    mean = statistics.fmean(latencies)
    p95 = latencies[int(len(latencies) * 0.95) - 1]

    print("== latency (ms) ==")
    print(f"mean: {mean:.2f}")
    print(f"median: {statistics.median(latencies):.2f}")
    print(f"p95: {p95:.2f}")
    print(f"min: {latencies[0]:.2f}")
    print(f"max: {latencies[-1]:.2f}")
    print(f"throughput: {1000.0 / mean:.1f} FPS")

    return 0


if __name__ == "__main__":
    sys.exit(main())
