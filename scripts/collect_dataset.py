"""
collect_dataset.py - Main script for collecting datasets from CARLA 0.9.16.

Running via Docker (Locally):
    ./docker/run.sh python scripts/collect_dataset.py --frames 10000

Arguments:
    --frames    Total number of frames to collect (default: 10000)
    --config    Path to carla_config.yaml (default: config/carla_config.yaml)
    --output    Path to output dataset (default: dataset/)
    --verbose   Enable verbose logging
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

import carla
import yaml
from tqdm import tqdm

# Add the project root to PYTHONPATH so carla_utils can be imported
sys.path.insert(0, str(Path(__file__).parent.parent))

from carla_utils import WorldManager, SensorManager, AnnotationExtractor, DatasetWriter
from carla_utils.analytics import generate_dashboard

# ── Graceful Shutdown Flag ───────────────────────────────────────────────────
_stop = False


def _handle_signal(sig, frame):
    global _stop
    print("\n⚠️  Termination signal received. Stopping after the current frame...")
    _stop = True


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ── Logging Setup ────────────────────────────────────────────────────────────

def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


# ── Main Logic ───────────────────────────────────────────────────────────────

def collect(cfg: dict, total_frames: int, output_dir: str) -> None:
    server_cfg = cfg["server"]
    col_cfg = cfg["collection"]
    cam_cfg = cfg["camera"]
    ann_cfg = cfg["annotation"]
    out_cfg = cfg["output"]

    world_mgr = WorldManager(
        host=server_cfg["host"],
        port=server_cfg["port"],
        timeout=server_cfg["timeout"],
    )

    dataset_writer = DatasetWriter(
        output_dir=output_dir,
        train_val_split=out_cfg["train_val_split"],
        image_format=out_cfg["image_format"],
        image_quality=out_cfg["image_quality"],
    )

    logger = logging.getLogger("collect")

    try:
        # Connect to the server
        world_mgr.connect()

        frames_collected = 0
        episode = 0

        pbar = tqdm(total=total_frames, unit="frame", desc="Dataset Collection", dynamic_ncols=True)

        while frames_collected < total_frames and not _stop:
            episode += 1
            frames_this_episode = 0
            max_frames_episode = col_cfg["frames_per_episode"]

            # ── New Episode: Random Map + Weather ────────────────────────────
            map_name = world_mgr.load_random_map(col_cfg["maps"])
            weather = world_mgr.set_random_weather(col_cfg["weather"])
            logger.info("Episode %d: map=%s weather=%s", episode, map_name, weather)

            # Spawn NPCs
            world_mgr.spawn_npc_vehicles(col_cfg["npc_vehicles"])
            world_mgr.spawn_npc_walkers(col_cfg["npc_pedestrians"])

            # Spawn ego-vehicle
            ego = world_mgr.spawn_ego_vehicle()

            # Move spectator camera (CARLA window) to the ego-vehicle
            spectator = world_mgr.world.get_spectator()
            transform = ego.get_transform()
            transform.location.z += 2.0  # Slightly above the roof
            spectator.set_transform(transform)

            # Initialize sensors
            sensor_mgr = SensorManager(
                world=world_mgr.world,
                ego_vehicle=ego,
                width=cam_cfg["width"],
                height=cam_cfg["height"],
                fov=cam_cfg["fov"],
            )
            sensor_mgr.spawn_all()

            # Warmup: tick a few times so NPCs start moving
            for _ in range(20):
                world_mgr.tick()

            # Initialize annotation extractor
            ann_extractor = AnnotationExtractor(
                world=world_mgr.world,
                img_width=cam_cfg["width"],
                img_height=cam_cfg["height"],
                min_bbox_area=ann_cfg.get("min_bbox_area", 400.0),
            )

            capture_every = cam_cfg.get("fps", 10)  # Capture every N ticks
            tick_count = 0

            # ── Episode Frame Collection Loop ────────────────────────────────
            try:
                while (
                    frames_this_episode < max_frames_episode
                    and frames_collected < total_frames
                    and not _stop
                ):
                    world_mgr.tick()
                    tick_count += 1

                    # Update spectator camera to track the vehicle
                    spectator = world_mgr.world.get_spectator()
                    transform = ego.get_transform()
                    spectator.set_transform(carla.Transform(
                        transform.location + carla.Location(z=20),
                        carla.Rotation(pitch=-90)
                    ))

                    if tick_count % capture_every != 0:
                        continue

                    # Get sensor data
                    sensor_data = sensor_mgr.get_data(timeout=2.0)
                    if sensor_data.rgb is None:
                        continue

                    # Extract annotations
                    bboxes = ann_extractor.extract(
                        instance_map=sensor_data.instance,
                        ego_id=ego.id,
                    )

                    # Save frame
                    dataset_writer.write_frame(
                        sensor_data=sensor_data,
                        bboxes=bboxes,
                        frame_id=frames_collected,
                    )

                    frames_collected += 1
                    frames_this_episode += 1

                    # Update progress bar
                    stats = dataset_writer.get_stats()
                    class_counts = stats["class_counts"]
                    pbar.set_postfix({
                        "map": map_name[:6],
                        "🚶": class_counts.get("pedestrian", 0),
                        "🚗": class_counts.get("vehicle", 0),
                        "🚧": class_counts.get("obstacle", 0),
                    })
                    pbar.update(1)

            finally:
                sensor_mgr.destroy()
                world_mgr.cleanup()

        pbar.close()

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error("Error: %s", e, exc_info=True)
        raise
    finally:
        try:
            world_mgr.cleanup()
        except Exception:
            pass
        dataset_writer.print_stats()
        generate_dashboard(output_dir, dataset_writer.get_stats())


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dataset collection script for CV training from CARLA simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--frames", type=int, default=10000,
                        help="Total number of frames to collect")
    parser.add_argument("--config", type=str, default="config/carla_config.yaml",
                        help="Path to CARLA config yaml")
    parser.add_argument("--output", type=str, default="scripts/dataset",
                        help="Output directory for the dataset")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose (DEBUG) logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger("main")
    logger.info("🚀 Starting dataset collection: %d frames → %s", args.frames, args.output)

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config not found: %s", config_path)
        sys.exit(1)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    start_time = time.time()
    collect(cfg, args.frames, args.output)
    elapsed = time.time() - start_time

    logger.info("✅ Finished in %.1f minutes", elapsed / 60)


if __name__ == "__main__":
    main()
