"""Export a trained model to ONNX and verify it matches PyTorch.

TensorRT engines are built on the target device (Jetson), because the engine is
tied to the GPU and TensorRT version. ONNX is the portable artefact that is
produced here and shipped.

Usage:
    python scripts/export_model.py --weights models/best.pt --out models/best.onnx
    python scripts/export_model.py --weights models/best.pt --out models/best.onnx \
        --images dataset_v4/images/val --verify 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.detector import Detector  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO to ONNX and verify")
    parser.add_argument("--weights", required=True, help="Path to the .pt model")
    parser.add_argument("--out", default=None, help="Output .onnx path")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--images", default=None, help="Folder with verification frames")
    parser.add_argument("--verify", type=int, default=25, help="Frames to compare")
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def collect_images(folder: str | None, limit: int) -> list[Path]:
    if folder is None:
        return []
    root = Path(folder)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".png"))
    return paths[:limit]


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_boxes(reference, candidate, threshold: float = 0.5) -> tuple[int, int, int]:
    """Greedy matching by IoU and class. Returns (matched, missing, extra)."""
    used = set()
    matched = 0
    for ref in reference:
        best_index = -1
        best_iou = threshold
        for index, cand in enumerate(candidate):
            if index in used or cand.class_id != ref.class_id:
                continue
            score = iou(ref.to_xyxy(), cand.to_xyxy())
            if score >= best_iou:
                best_iou = score
                best_index = index
        if best_index >= 0:
            used.add(best_index)
            matched += 1
    missing = len(reference) - matched
    extra = len(candidate) - matched
    return matched, missing, extra


def main() -> int:
    args = parse_args()

    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.exists():
        print(f"weights not found: {weights}")
        return 1

    output = Path(args.out) if args.out else weights.with_suffix(".onnx")

    print(f"exporting {weights} -> {output} (imgsz={args.imgsz})")
    model = YOLO(str(weights))
    exported = model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=12)
    exported_path = Path(exported)
    if exported_path != output:
        output.parent.mkdir(parents=True, exist_ok=True)
        exported_path.replace(output)
    print(f"exported: {output} ({output.stat().st_size / 1e6:.1f} MB)")

    images = collect_images(args.images, args.verify)
    if not images:
        print("no verification images supplied; skipping equivalence check")
        return 0

    torch_detector = Detector(weights, device=args.device, image_size=args.imgsz)
    onnx_detector = Detector(output, device="cpu", image_size=args.imgsz)

    total_ref = 0
    total_matched = 0
    total_missing = 0
    total_extra = 0
    worst = 1.0

    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        reference = torch_detector.detect(frame)
        candidate = onnx_detector.detect(frame)
        matched, missing, extra = match_boxes(reference, candidate)
        total_ref += len(reference)
        total_matched += matched
        total_missing += missing
        total_extra += extra
        if reference:
            worst = min(worst, matched / len(reference))

    print("== equivalence ==")
    print(f"frames: {len(images)}")
    print(f"reference boxes: {total_ref}")
    print(f"matched: {total_matched}, missing: {total_missing}, extra: {total_extra}")
    print(f"worst frame recall: {worst:.3f}")

    if total_ref and total_missing > max(2, total_ref * 0.02):
        print("FAIL: ONNX misses more than 2% of the PyTorch detections")
        return 2

    print("OK: ONNX matches PyTorch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
