"""dataset_writer.py - writes frames, labels, depth and a dataset manifest.

Key properties:
  * the train/val split is decided per episode, never per frame, so frames from
    one drive cannot leak into both splits;
  * file names carry the episode: ``ep003_f000123.jpg``;
  * depth is stored as float16 metres in ``.npy`` (a colourised PNG is written
    separately, only for human inspection);
  * a manifest with all counters is written at the end, so statistics have a
    single source of truth.

YOLO annotation format (.txt): ``<class_id> <cx> <cy> <w> <h>``, normalised.
"""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .annotation_extractor import BBox2D

logger = logging.getLogger(__name__)

CLASS_NAMES = {
    0: "pedestrian",
    1: "cyclist",
    2: "car",
    3: "truck",
    4: "motorcycle",
}


def max_episode_on_disk(output_dir: str | Path) -> int:
    """Highest episode number already present under ``images/``.

    Chunked collection must not compute episode numbers with arithmetic on the
    chunk size: early-ended episodes break that assumption and two chunks can
    reuse the same number. Always continue after the highest episode on disk.
    """
    root = Path(output_dir) / "images"
    if not root.is_dir():
        return 0
    highest = 0
    for path in root.glob("*/*.jpg"):
        stem = path.stem
        if not stem.startswith("ep"):
            continue
        try:
            episode = int(stem[2:].split("_", 1)[0])
        except ValueError:
            continue
        highest = max(highest, episode)
    return highest


class DatasetWriter:
    """Writes frames and YOLO annotations to disk."""

    def __init__(
        self,
        output_dir: str | Path,
        train_val_split: float = 0.8,
        image_format: str = "jpg",
        image_quality: int = 95,
        seed: int = 42,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.train_val_split = train_val_split
        self.image_format = image_format
        self.image_quality = image_quality
        self.seed = seed

        self.frame_count = 0
        self.train_count = 0
        self.val_count = 0
        self.empty_frames = 0
        self.class_counts: dict[int, int] = defaultdict(int)
        self.episode_split: dict[int, str] = {}
        self.episode_frames: dict[int, int] = defaultdict(int)
        self.episode_objects: dict[int, int] = defaultdict(int)

        for split in ("train", "val"):
            for sub in ("images", "labels", "depth", "lidar", "visualizations"):
                (self.output_dir / sub / split).mkdir(parents=True, exist_ok=True)

        logger.info("DatasetWriter initialized at: %s", self.output_dir)

    # ── Split ────────────────────────────────────────────────────────────────

    def split_for(self, episode_id: int) -> str:
        """Deterministic split per episode: all frames of an episode share it."""
        split = self.episode_split.get(episode_id)
        if split is None:
            rng = random.Random(f"{self.seed}:{episode_id}")
            split = "train" if rng.random() < self.train_val_split else "val"
            self.episode_split[episode_id] = split
        return split

    # ── Write frame ──────────────────────────────────────────────────────────

    def write_frame(
        self,
        sensor_data,
        bboxes: list[BBox2D],
        frame_id: Optional[int] = None,
        episode_id: int = 0,
    ) -> Optional[str]:
        """Saves image, labels, depth, LiDAR and a visualisation for one frame."""
        if frame_id is None:
            frame_id = self.frame_count

        split = self.split_for(episode_id)
        stem = f"ep{episode_id:03d}_f{frame_id:06d}"

        img_h, img_w = sensor_data.rgb.shape[:2]

        img_path = self.output_dir / "images" / split / f"{stem}.{self.image_format}"
        lbl_path = self.output_dir / "labels" / split / f"{stem}.txt"
        depth_path = self.output_dir / "depth" / split / f"{stem}.npy"
        depth_vis_path = self.output_dir / "depth" / split / f"{stem}_vis.png"
        lidar_path = self.output_dir / "lidar" / split / f"{stem}.bin"
        vis_path = self.output_dir / "visualizations" / split / f"{stem}.jpg"

        if img_path.exists():
            raise FileExistsError(
                f"refusing to overwrite {img_path}; episode numbers must be unique"
            )

        try:
            encode_params = []
            if self.image_format == "jpg":
                # OpenCV writes 4:2:0 by default whatever the quality, so the
                # colour channels are stored at half resolution and coloured
                # edges (pedestrian clothes, signs, lamps) bleed. 4:4:4 costs
                # about a third more bytes and keeps the colour.
                encode_params = [
                    cv2.IMWRITE_JPEG_QUALITY, self.image_quality,
                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
                ]
            cv2.imwrite(str(img_path), sensor_data.rgb, encode_params)
        except Exception as error:  # noqa: BLE001
            logger.error("Failed to write image %s: %s", img_path, error)
            return None

        lines = []
        vis_img = sensor_data.rgb.copy()
        colors = {0: (0, 255, 0), 1: (255, 0, 0), 2: (0, 0, 255),
                  3: (255, 255, 255), 4: (0, 165, 255)}

        for bbox in bboxes:
            class_id, cx, cy, w, h = bbox.to_yolo(img_w, img_h)

            if not (0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1):
                logger.debug("Skipping invalid bbox: cls=%d cx=%.3f cy=%.3f w=%.3f h=%.3f",
                             class_id, cx, cy, w, h)
                continue

            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            self.class_counts[class_id] += 1
            self.episode_objects[episode_id] += 1

            x1, y1 = int(bbox.x_min), int(bbox.y_min)
            x2, y2 = int(bbox.x_max), int(bbox.y_max)
            color = colors.get(class_id, (255, 255, 255))
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
            label = CLASS_NAMES.get(class_id, str(class_id))
            cv2.putText(vis_img, label, (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        lbl_path.write_text("\n".join(lines))
        cv2.imwrite(str(vis_path), vis_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 85,
                     cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                     cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])

        if sensor_data.depth is not None:
            # Metric depth, float16 metres: half the disk of float32, enough
            # precision for 0-100 m. The PNG next to it is only for the eye.
            # Annotation uses the in-memory float32 array, not this file.
            np.save(depth_path, sensor_data.depth.astype(np.float16))
            normalised = np.clip(sensor_data.depth, 0, 1000.0) / 1000.0
            depth_uint8 = (normalised * 255.0).astype(np.uint8)
            cv2.imwrite(str(depth_vis_path), cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET))

        if sensor_data.lidar is not None:
            sensor_data.lidar.tofile(str(lidar_path))

        self.frame_count += 1
        self.episode_frames[episode_id] += 1
        if split == "train":
            self.train_count += 1
        else:
            self.val_count += 1
        if not lines:
            self.empty_frames += 1

        return str(img_path)

    # ── Statistics and manifest ──────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {
            "total_frames": self.frame_count,
            "train_frames": self.train_count,
            "val_frames": self.val_count,
            "empty_frames": self.empty_frames,
            "class_counts": {
                CLASS_NAMES.get(key, str(key)): value
                for key, value in self.class_counts.items()
            },
        }

    def print_stats(self) -> None:
        stats = self.get_stats()
        logger.info("=" * 50)
        logger.info("📊 Dataset Statistics")
        logger.info("=" * 50)
        logger.info("Total frames:  %d", stats["total_frames"])
        logger.info("  Train:       %d", stats["train_frames"])
        logger.info("  Val:         %d", stats["val_frames"])
        logger.info("  Empty:       %d", stats["empty_frames"])
        logger.info("Objects by class:")
        for name, count in stats["class_counts"].items():
            logger.info("  %-15s %d", name + ":", count)
        logger.info("=" * 50)

    def write_manifest(self, extra: dict | None = None) -> Path:
        """Writes dataset.yaml and manifest.json; merges with a previous manifest.

        A chunked collection restarts the process, so the manifest must be
        accumulated, not overwritten.
        """
        manifest_path = self.output_dir / "manifest.json"
        previous: dict = {}
        if manifest_path.exists():
            try:
                previous = json.loads(manifest_path.read_text())
            except json.JSONDecodeError:
                previous = {}

        merged_counts: dict[str, int] = dict(previous.get("class_counts", {}))
        for key, value in self.class_counts.items():
            name = CLASS_NAMES.get(key, str(key))
            merged_counts[name] = merged_counts.get(name, 0) + value

        merged_episodes: dict[str, dict] = dict(previous.get("episodes", {}))
        for episode in self.episode_split:
            merged_episodes[str(episode)] = {
                "split": self.episode_split[episode],
                "frames": self.episode_frames[episode],
                "objects": self.episode_objects[episode],
            }

        manifest = {
            "frames": previous.get("frames", 0) + self.frame_count,
            "train": previous.get("train", 0) + self.train_count,
            "val": previous.get("val", 0) + self.val_count,
            "empty": previous.get("empty", 0) + self.empty_frames,
            "split": "episode",
            "seed": self.seed,
            "train_val_split": self.train_val_split,
            "class_counts": merged_counts,
            "episodes": merged_episodes,
            "chunks": previous.get("chunks", 0) + 1,
        }
        if extra:
            manifest.update(extra)

        manifest_path.write_text(json.dumps(manifest, indent=2))

        dataset_yaml = self.output_dir / "dataset.yaml"
        names = "\n".join(f"  {index}: {name}" for index, name in CLASS_NAMES.items())
        dataset_yaml.write_text(
            f"path: {self.output_dir.resolve()}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"names:\n{names}\n"
        )

        logger.info("Manifest: %s", manifest_path)
        logger.info("dataset.yaml: %s", dataset_yaml)
        return manifest_path
