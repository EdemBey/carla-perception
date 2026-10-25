"""
verify_dataset.py — Visual verification of dataset annotations.

Draws bounding boxes on random frames, shows class statistics.

Usage:
    ./docker/run.sh python scripts/verify_dataset.py
    ./docker/run.sh python scripts/verify_dataset.py --samples 30 --output verify_output/
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Colors for each class (BGR)
CLASS_COLORS = {
    0: (0, 255, 120),    # pedestrian - green
    1: (0, 120, 255),    # vehicle - blue
    2: (0, 200, 255),    # obstacle - yellow
}

CLASS_NAMES = {
    0: "pedestrian",
    1: "vehicle",
    2: "obstacle",
}


def draw_bboxes(image: np.ndarray, label_path: Path) -> tuple[np.ndarray, int]:
    """Draws bounding boxes on an image. Returns the image and the object count."""
    img = image.copy()
    h, w = img.shape[:2]
    count = 0

    if not label_path.exists():
        return img, 0

    for line in label_path.read_text().strip().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        cls_id = int(parts[0])
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)

        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        name = CLASS_NAMES.get(cls_id, str(cls_id))

        # Rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label with background
        label = f"{name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        count += 1

    return img, count


def compute_stats(dataset_dir: Path) -> dict:
    """Computes statistics for the dataset."""
    stats = {
        "total": 0,
        "with_objects": 0,
        "empty": 0,
        "train": 0,
        "val": 0,
        "class_counts": defaultdict(int),
    }

    for split in ("train", "val"):
        label_dir = dataset_dir / "labels" / split
        if not label_dir.exists():
            continue

        for lbl_file in label_dir.glob("*.txt"):
            stats["total"] += 1
            stats[split] += 1

            lines = [l for l in lbl_file.read_text().strip().splitlines() if l.strip()]
            if lines:
                stats["with_objects"] += 1
                for line in lines:
                    parts = line.split()
                    if parts:
                        stats["class_counts"][int(parts[0])] += 1
            else:
                stats["empty"] += 1

    return stats


def print_stats(stats: dict) -> None:
    print("\n" + "=" * 55)
    print("📊 Dataset Statistics")
    print("=" * 55)
    print(f"{'Total frames:':<25} {stats['total']}")
    print(f"{'  Train:':<25} {stats['train']}")
    print(f"{'  Val:':<25} {stats['val']}")
    print(f"{'  With objects:':<25} {stats['with_objects']}")
    print(f"{'  Empty:':<25} {stats['empty']}")
    print()
    print("Objects by class:")
    for cls_id, count in sorted(stats["class_counts"].items()):
        name = CLASS_NAMES.get(cls_id, str(cls_id))
        bar_len = min(30, count // max(1, stats["total"] // 30))
        bar = "█" * bar_len
        print(f"  {name:<15} {count:>6}  {bar}")
    print("=" * 55 + "\n")


def verify(dataset_dir: Path, num_samples: int, output_dir: Path | None) -> None:
    """Main verification logic."""
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Statistics
    stats = compute_stats(dataset_dir)
    print_stats(stats)

    # Collect all image/label pairs
    pairs = []
    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.exists():
            continue
        for img_file in img_dir.glob("*.jpg"):
            lbl_file = lbl_dir / (img_file.stem + ".txt")
            pairs.append((img_file, lbl_file))

    if not pairs:
        logger.error("❌ No images found in %s", dataset_dir)
        return

    # Random sampling
    samples = random.sample(pairs, min(num_samples, len(pairs)))
    logger.info("Checking %d random frames...", len(samples))

    for i, (img_path, lbl_path) in enumerate(samples):
        image = cv2.imread(str(img_path))
        if image is None:
            logger.warning("Failed to read: %s", img_path)
            continue

        vis, count = draw_bboxes(image, lbl_path)

        # Add info overlay
        info = f"[{img_path.parent.name}] {img_path.name} | objects: {count}"
        cv2.putText(vis, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (30, 30, 30), 1, cv2.LINE_AA)

        if output_dir:
            out_path = output_dir / f"verify_{i:04d}_{img_path.name}"
            cv2.imwrite(str(out_path), vis)
        else:
            # Show in window (only if display is available)
            cv2.imshow("Dataset Verification (Q = exit, any key = next)", vis)
            key = cv2.waitKey(0)
            if key == ord("q") or key == 27:
                break

    if not output_dir:
        cv2.destroyAllWindows()
    else:
        logger.info("✅ Images saved to %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visual verification of dataset annotations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, default="dataset",
                        help="Path to dataset")
    parser.add_argument("--samples", type=int, default=20,
                        help="Number of random frames to check")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to folder (instead of showing window)")
    args = parser.parse_args()

    verify(
        dataset_dir=Path(args.dataset),
        num_samples=args.samples,
        output_dir=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
