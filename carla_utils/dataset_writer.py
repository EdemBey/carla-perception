"""
dataset_writer.py - Writes dataset frames and annotations in YOLO format.

Dataset Structure:
    dataset/
        images/
            train/  frame_00001.jpg ...
            val/    frame_01234.jpg ...
        labels/
            train/  frame_00001.txt ...
            val/    frame_01234.txt ...

YOLO Annotation Format (.txt):
    <class_id> <cx> <cy> <w> <h>
    <class_id> <cx> <cy> <w> <h>
    ... (one line per object)
"""

from __future__ import annotations

import logging
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .annotation_extractor import BBox2D

logger = logging.getLogger(__name__)

CLASS_NAMES = {0: "pedestrian", 1: "vehicle", 2: "obstacle", 3: "traffic_light", 4: "stop_sign"}


class DatasetWriter:
    """Writes frames and YOLO annotations to disk."""

    def __init__(
        self,
        output_dir: str | Path,
        train_val_split: float = 0.8,
        image_format: str = "jpg",
        image_quality: int = 95,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.train_val_split = train_val_split
        self.image_format = image_format
        self.image_quality = image_quality

        # Counters
        self.frame_count = 0
        self.train_count = 0
        self.val_count = 0
        self.class_counts: dict[int, int] = defaultdict(int)
        self.empty_frames = 0

        # Create directories
        for split in ("train", "val"):
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "visualizations" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "depth" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "lidar" / split).mkdir(parents=True, exist_ok=True)

        logger.info("DatasetWriter initialized at: %s", self.output_dir)

    # ── Write Frame ──────────────────────────────────────────────────────────

    def write_frame(
        self,
        sensor_data,
        bboxes: list[BBox2D],
        frame_id: Optional[int] = None,
    ) -> Optional[str]:
        """
        Saves the image, depth, LiDAR, and annotations.

        Args:
            sensor_data: SensorData object containing rgb, depth, lidar.
            bboxes: List of bounding boxes.
            frame_id: Frame ID (if None, internal counter is used).

        Returns:
            Path to the saved image or None on error.
        """
        if frame_id is None:
            frame_id = self.frame_count

        # Determine dataset split
        split = "train" if random.random() < self.train_val_split else "val"

        img_h, img_w = sensor_data.rgb.shape[:2]
        stem = f"frame_{frame_id:06d}"

        img_path = self.output_dir / "images" / split / f"{stem}.{self.image_format}"
        lbl_path = self.output_dir / "labels" / split / f"{stem}.txt"
        depth_path = self.output_dir / "depth" / split / f"{stem}.png"
        lidar_path = self.output_dir / "lidar" / split / f"{stem}.bin"

        # Save image
        try:
            encode_params = []
            if self.image_format == "jpg":
                encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.image_quality]
            cv2.imwrite(str(img_path), sensor_data.rgb, encode_params)
        except Exception as e:
            logger.error("Failed to write image %s: %s", img_path, e)
            return None

        # Save annotations and draw visualizations
        lines = []
        vis_img = sensor_data.rgb.copy()
        colors = {0: (0, 255, 0), 1: (255, 0, 0), 2: (0, 0, 255)} # BGR colors
        
        for bbox in bboxes:
            class_id, cx, cy, w, h = bbox.to_yolo(img_w, img_h)

            # Sanity check
            if not (0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1):
                logger.debug("Skipping invalid bbox: cls=%d cx=%.3f cy=%.3f w=%.3f h=%.3f",
                             class_id, cx, cy, w, h)
                continue

            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            self.class_counts[class_id] += 1
            
            # Draw bounding box on visualization image
            x1, y1 = int(bbox.x_min), int(bbox.y_min)
            x2, y2 = int(bbox.x_max), int(bbox.y_max)
            color = colors.get(class_id, (255, 255, 255))
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
            label = f"{CLASS_NAMES.get(class_id, 'unknown')}"
            cv2.putText(vis_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        lbl_path.write_text("\n".join(lines))
        
        # Save visualization image
        vis_path = self.output_dir / "visualizations" / split / f"{stem}.jpg"
        cv2.imwrite(str(vis_path), vis_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        # Save Depth Map (colorize using JET colormap)
        if sensor_data.depth is not None:
            depth_normalized = np.clip(sensor_data.depth, 0, 1000.0) / 1000.0
            depth_uint8 = (depth_normalized * 255.0).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
            cv2.imwrite(str(depth_path), depth_color)
            
        # Save LiDAR (binary float32 array)
        if sensor_data.lidar is not None:
            sensor_data.lidar.tofile(str(lidar_path))

        # Update counters
        self.frame_count += 1
        if split == "train":
            self.train_count += 1
        else:
            self.val_count += 1

        if not lines:
            self.empty_frames += 1

        return str(img_path)

    # ── Statistics ───────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Returns dataset statistics."""
        return {
            "total_frames": self.frame_count,
            "train_frames": self.train_count,
            "val_frames": self.val_count,
            "empty_frames": self.empty_frames,
            "class_counts": {
                CLASS_NAMES.get(k, str(k)): v
                for k, v in self.class_counts.items()
            },
        }

    def print_stats(self) -> None:
        """Prints formatted statistics to the log."""
        stats = self.get_stats()
        logger.info("=" * 50)
        logger.info("📊 Dataset Statistics")
        logger.info("=" * 50)
        logger.info("Total frames:  %d", stats["total_frames"])
        logger.info("  Train:       %d", stats["train_frames"])
        logger.info("  Val:         %d", stats["val_frames"])
        logger.info("  Empty:       %d", stats["empty_frames"])
        logger.info("Objects by class:")
        for cls_name, count in stats["class_counts"].items():
            logger.info("  %-15s %d", cls_name + ":", count)
        logger.info("=" * 50)
