"""
collect_dataset.py - Main script for collecting datasets from CARLA 0.9.15.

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
import getpass
import logging
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import carla
import yaml
from tqdm import tqdm

# Add the project root to PYTHONPATH so carla_utils can be imported
sys.path.insert(0, str(Path(__file__).parent.parent))

from carla_utils import WorldManager, SensorManager, DatasetWriter
from carla_utils.dataset_writer import max_episode_on_disk
from carla_utils.sign_writer import SignWriter  # noqa: E402
from carla_utils.analytics import generate_dashboard
from carla_utils.annotation_projection import ProjectionAnnotator, parked_vehicle_labels
from carla_utils.telemetry import TelemetryWriter

# ── Graceful Shutdown Flag ───────────────────────────────────────────────────
_stop = False


def _handle_signal(sig, frame):
    global _stop
    print("\n⚠️  Termination signal received. Stopping after the current frame...")
    _stop = True


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def _speed_of(actor: carla.Actor) -> float:
    velocity = actor.get_velocity()
    return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)


# ── Logging Setup ────────────────────────────────────────────────────────────

def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


# ── Main Logic ───────────────────────────────────────────────────────────────

def collect(cfg: dict, total_frames: int, output_dir: str, episode_offset: int = 0,
            max_ticks: int | None = None,
            allow_tick_mismatch: bool = False,
            signs_out: str | None = None) -> None:
    server_cfg = cfg["server"]
    col_cfg = cfg["collection"]
    cam_cfg = cfg["camera"]
    ann_cfg = cfg["annotation"]
    out_cfg = cfg["output"]

    # Saved-frame spacing and the sensor period must match: the capture loop
    # consumes exactly one sensor frame per capture tick.
    _fixed_delta = 0.05
    _capture_every = cam_cfg.get("fps", 10)
    _sensor_tick = cam_cfg.get("sensor_tick", 0.5)
    _expected_tick = _capture_every * _fixed_delta
    if abs(_sensor_tick - _expected_tick) > 1e-6 and not allow_tick_mismatch:
        raise ValueError(
            f"camera.sensor_tick={_sensor_tick} does not match "
            f"camera.fps={_capture_every} at {_fixed_delta}s per tick "
            f"(expected {_expected_tick}). Saved frames and sensor frames "
            "must be produced at the same rate."
        )

    world_mgr = WorldManager(
        host=server_cfg["host"],
        port=server_cfg["port"],
        timeout=server_cfg["timeout"],
    )

    sign_writer = None
    dataset_writer = DatasetWriter(
        output_dir=output_dir,
        train_val_split=out_cfg["train_val_split"],
        image_format=out_cfg["image_format"],
        image_quality=out_cfg["image_quality"],
    )

    telemetry_writer = TelemetryWriter(output_dir)

    logger = logging.getLogger("collect")

    seed = col_cfg.get("seed", 42) + episode_offset
    random.seed(seed)

    try:
        # Connect to the server
        world_mgr.connect()
        if world_mgr.traffic_manager is not None:
            world_mgr.traffic_manager.set_random_device_seed(seed)

        frames_collected = 0
        # A tick budget bounds a run by simulated time rather than by saved
        # frames. The empty and stopped filters drop frames before the counter
        # is incremented, so a frames-based bound measures something else.
        ticks_total = 0
        dropped_empty = 0
        dropped_stopped = 0
        # Never trust the chunk arithmetic: early-ended episodes make the
        # requested offset stale, and two chunks can reuse the same number.
        episode = max(episode_offset, max_episode_on_disk(output_dir))
        logger.info("Starting after episode %d", episode)

        pbar = tqdm(total=total_frames, unit="frame", desc="Dataset Collection", dynamic_ncols=True)

        failures = 0

        while (frames_collected < total_frames and not _stop
               and (max_ticks is None or ticks_total < max_ticks)):
            episode += 1
            existing = list((Path(output_dir) / "images").glob(f"*/ep{episode:03d}_f*.jpg"))
            if existing:
                raise RuntimeError(
                    f"episode {episode} already exists ({existing[0]}); "
                    "refusing to overwrite"
                )
            frames_this_episode = 0
            max_frames_episode = col_cfg["frames_per_episode"]
            sensor_mgr = None
            frames_before_episode = frames_collected

            try:
                # ── New Episode: Random Map + Weather ────────────────────────
                map_name = world_mgr.load_random_map(col_cfg["maps"])
                weather = world_mgr.set_random_weather(col_cfg["weather"])
                logger.info("Episode %d: map=%s weather=%s", episode, map_name, weather)

                # Spawn NPCs (ego first: pedestrians are placed near it)
                world_mgr.spawn_npc_vehicles(col_cfg["npc_vehicles"])
                world_mgr.spawn_npc_cyclists(col_cfg.get("npc_cyclists", 0))
                world_mgr.spawn_npc_motorcycles(col_cfg.get("npc_motorcycles", 0))

                ego = world_mgr.spawn_ego_vehicle()

                map_peds = col_cfg.get("pedestrians_by_map", {}).get(map_name, {})
                background_peds = map_peds.get(
                    "background", col_cfg["npc_pedestrians"]
                )
                ahead_peds = map_peds.get(
                    "ahead", col_cfg.get("pedestrians_ahead", 0)
                )
                world_mgr.spawn_npc_walkers(
                    background_peds,
                    near_radius=col_cfg.get("pedestrian_near_radius", 35.0),
                    ahead_distance=col_cfg.get("pedestrian_ahead_distance", 25.0),
                )
                world_mgr.spawn_pedestrians_sidewalk(ahead_peds)

                # Weather-dependent tire friction (dry / wet / fog)
                world_mgr.apply_friction()

                telemetry_writer.start_episode(
                    episode=episode,
                    map_name=map_name,
                    weather=weather,
                    friction=world_mgr.friction,
                )

                # Move spectator camera (CARLA window) to the ego-vehicle
                spectator = world_mgr.world.get_spectator()
                transform = ego.get_transform()
                transform.location.z += 2.0  # Slightly above the roof
                spectator.set_transform(transform)

                # Initialize sensors
                capture_every = cam_cfg.get("fps", 10)  # Capture every N ticks
                sensor_mgr = SensorManager(
                    world=world_mgr.world,
                    ego_vehicle=ego,
                    width=cam_cfg["width"],
                    height=cam_cfg["height"],
                    fov=cam_cfg["fov"],
                    sensor_tick=cam_cfg.get("sensor_tick", 0.5),
                    shutter_speed=cam_cfg.get("shutter_speed"),
                    exposure_compensation=cam_cfg.get("exposure_compensation"),
                )
                sensor_mgr.spawn_all()

                # Warmup: tick a few times so NPCs start moving
                for _ in range(20):
                    world_mgr.tick()

                # The warm-up rendered sensor frames nobody consumed. Drop
                # them: otherwise the first captured frame is one sensor
                # period older than the ego pose used to annotate it.
                sensor_mgr.drain()

                # Discover the sensor's own phase. A camera with sensor_tick
                # renders on a schedule that is independent of the tick counter:
                # it starts at whatever world frame it was spawned on. Capturing
                # on `tick_count % capture_every` therefore lands between two
                # sensor frames and picks up the previous one, which is exactly
                # the desynchronisation the guard below exists to catch.
                sensor_phase = None
                for _ in range(capture_every * 2):
                    world_mgr.tick()
                    probe = sensor_mgr.get_data(timeout=0.05)
                    if probe.rgb is not None and probe.rgb_frame is not None:
                        sensor_phase = probe.rgb_frame % capture_every
                        break
                if sensor_phase is None:
                    logger.warning("Could not determine the sensor phase; "
                                   "falling back to tick-count capture")
                else:
                    logger.info("Sensor phase: world frame %% %d == %d",
                                capture_every, sensor_phase)

                # Initialize annotation extractor (3D boxes projected through the camera)
                ann_extractor = ProjectionAnnotator(
                    world=world_mgr.world,
                    width=cam_cfg["width"],
                    height=cam_cfg["height"],
                    fov=cam_cfg["fov"],
                    min_area=ann_cfg.get("min_bbox_area", 100.0),
                    # Pedestrians are physically small: a 400 px² floor would drop
                    # them beyond ~15 m, which is exactly the range the report cares
                    # about.
                    min_area_by_class={
                        0: ann_cfg.get("min_area_pedestrian", 80.0),
                        1: ann_cfg.get("min_area_cyclist", 120.0),
                        4: ann_cfg.get("min_area_motorcycle", 200.0),
                    },
                )

                # Parked cars are map meshes, not actors; without this they
                # are visible in the image and absent from the labels.
                parked_labels = (parked_vehicle_labels()
                                 if ann_cfg.get("annotate_parked_vehicles", True)
                                 else None)

                tick_count = 0
                max_standstill_s = col_cfg.get("max_standstill_s", 0.0)
                standstill_since = None
                empty_keep_ratio = col_cfg.get("empty_frame_keep_ratio", 1.0)
                max_stopped_ratio = col_cfg.get("max_stopped_ratio", 0.0)
                min_frames_for_ratio = col_cfg.get("min_frames_for_ratio", 100)
                stopped_frames_episode = 0
                desync_frames = 0
                stopped_keep_ratio = col_cfg.get("stopped_frame_keep_ratio", 1.0)

                # ── Episode Frame Collection Loop ────────────────────────────
                while (
                    frames_this_episode < max_frames_episode
                    and frames_collected < total_frames
                    and not _stop
                    and (max_ticks is None or ticks_total < max_ticks)
                ):
                    world_frame = world_mgr.tick()
                    tick_count += 1
                    ticks_total += 1

                    # The server can crash mid-episode and destroy all actors.
                    if not ego.is_alive:
                        raise RuntimeError("ego vehicle was destroyed")

                    sim_time = world_mgr.world.get_snapshot().timestamp.elapsed_seconds
                    speed = _speed_of(ego)
                    if max_standstill_s > 0:
                        if speed < 0.5:
                            if standstill_since is None:
                                standstill_since = sim_time
                            elif sim_time - standstill_since >= max_standstill_s:
                                logger.info(
                                    "Episode %d: ego stood still for %.1f s; ending episode",
                                    episode, sim_time - standstill_since,
                                )
                                break
                        else:
                            standstill_since = None

                    # Update spectator camera to track the vehicle
                    spectator = world_mgr.world.get_spectator()
                    transform = ego.get_transform()
                    spectator.set_transform(carla.Transform(
                        transform.location + carla.Location(z=20),
                        carla.Rotation(pitch=-90)
                    ))

                    # Walkers stop for good once they reach their destination;
                    # send them somewhere new every 10 s of sim time.
                    if tick_count % 200 == 0:
                        world_mgr.retarget_idle_walkers()

                    # Capture on the sensor's phase, not on the tick counter.
                    if sensor_phase is not None:
                        if world_frame % capture_every != sensor_phase:
                            continue
                    elif tick_count % capture_every != 0:
                        continue

                    # Get sensor data
                    sensor_data = sensor_mgr.get_data(
                        timeout=2.0,
                        expected_frame=world_frame if sensor_phase is not None else None,
                    )
                    if sensor_data.rgb is None:
                        continue

                    # The annotation below uses the live actor transforms, i.e.
                    # the state at `world_frame`. If the image belongs to a
                    # different frame, the projected boxes do not match the
                    # pixels. Drop the frame rather than write a wrong label.
                    if sensor_data.rgb_frame != world_frame:
                        desync_frames += 1
                        if desync_frames <= 3:
                            logger.warning(
                                "Episode %d: RGB frame %s != world frame %s; "
                                "dropping frame",
                                episode, sensor_data.rgb_frame, world_frame,
                            )
                        continue
                    if (sensor_data.depth is not None
                            and sensor_data.depth_frame != sensor_data.rgb_frame):
                        desync_frames += 1
                        logger.warning(
                            "Episode %d: depth frame %s != RGB frame %s; "
                            "dropping frame",
                            episode, sensor_data.depth_frame, sensor_data.rgb_frame,
                        )
                        continue

                    # Extract annotations from 3D geometry projected into the camera
                    bboxes = ann_extractor.extract(
                        camera=sensor_mgr.rgb_sensor,
                        ego_id=ego.id,
                        depth=sensor_data.depth,
                        parked_labels=parked_labels,
                    )

                    # Keep only a fraction of empty frames: they are useful as
                    # negatives, but 46% empty (dataset_v5) skews the metrics.
                    if not bboxes and random.random() > empty_keep_ratio:
                        dropped_empty += 1
                        continue

                    # A stopped ego without a pedestrian is a queue of cars.
                    # Keep only a fraction of those; keep every stopped frame
                    # that contains a pedestrian.
                    has_pedestrian = any(b.class_id == 0 for b in bboxes)
                    if (speed < 0.5 and not has_pedestrian
                            and random.random() > stopped_keep_ratio):
                        dropped_stopped += 1
                        continue

                    if signs_out:
                        if sign_writer is None:
                            sign_writer = SignWriter(
                                signs_out, ann_extractor, world_mgr.world,
                                cam_cfg["width"], cam_cfg["height"])
                        sign_writer.write(
                            stem=f"ep{episode:03d}_f{frames_collected:06d}",
                            camera=sensor_mgr.rgb_sensor,
                            depth=sensor_data.depth,
                        )

                    # Save frame
                    dataset_writer.write_frame(
                        sensor_data=sensor_data,
                        bboxes=bboxes,
                        frame_id=frames_collected,
                        episode_id=episode,
                    )

                    telemetry_writer.write_frame(
                        episode=episode,
                        frame_id=frames_collected,
                        sim_time=sim_time,
                        ego=ego,
                        bboxes=bboxes,
                        world=world_mgr.world,
                    )

                    frames_collected += 1
                    frames_this_episode += 1
                    if speed < 0.5:
                        stopped_frames_episode += 1
                    if (max_stopped_ratio > 0
                            and frames_this_episode >= min_frames_for_ratio
                            and stopped_frames_episode / frames_this_episode
                            > max_stopped_ratio):
                        logger.info(
                            "Episode %d: stopped in %.0f%% of %d frames; "
                            "ending episode",
                            episode,
                            100.0 * stopped_frames_episode / frames_this_episode,
                            frames_this_episode,
                        )
                        break

                    # Update progress bar
                    stats = dataset_writer.get_stats()
                    class_counts = stats["class_counts"]
                    pbar.set_postfix({
                        "map": map_name[:6],
                        "ped": class_counts.get("pedestrian", 0) + class_counts.get("child", 0),
                        "car": class_counts.get("car", 0),
                        "cyc": class_counts.get("cyclist", 0),
                        "moto": class_counts.get("motorcycle", 0),
                    })
                    pbar.update(1)

                if desync_frames:
                    logger.warning("Episode %d: %d frames dropped as desynchronised",
                                   episode, desync_frames)

                failures = 0

            except Exception as error:  # noqa: BLE001
                # A crashed server destroys every actor. Skip the rest of this
                # episode instead of killing the whole collection run.
                logger.error("Episode %d failed after %d frames: %s",
                             episode, frames_collected - frames_before_episode, error)
                failures += 1
                if failures >= 5:
                    logger.error("Five episodes failed in a row; stopping")
                    raise
            finally:
                if sign_writer is not None:
                    sign_writer.close()
                    sign_writer = None
                telemetry_writer.end_episode()
                if sensor_mgr is not None:
                    try:
                        sensor_mgr.destroy()
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    world_mgr.cleanup()
                except Exception:  # noqa: BLE001
                    pass

        pbar.close()

        logger.info(
            "Collection totals: %d ticks, %d frames saved, "
            "%d dropped by the empty filter, %d by the stopped filter",
            ticks_total, frames_collected, dropped_empty, dropped_stopped,
        )

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error("Error: %s", e, exc_info=True)
        raise
    finally:
        if sign_writer is not None:
            sign_writer.close()
        try:
            world_mgr.cleanup()
        except Exception:
            pass
        dataset_writer.print_stats()
        dataset_writer.write_manifest()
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
    parser.add_argument("--episode-offset", type=int, default=0,
                        help="Start episode numbering from this value (resume)")
    parser.add_argument("--allow-shared", action="store_true",
                        help="Allow writing into the shared dataset_v4 (owner only)")
    parser.add_argument("--max-ticks", type=int, default=None,
                        help="Stop after this many simulation ticks (throughput "
                             "benchmarking; the frame filters run before the "
                             "frame counter, so ticks are the honest bound)")
    parser.add_argument("--allow-tick-mismatch", action="store_true",
                        help="BENCHMARK ONLY: allow sensor_tick to differ from "
                             "fps * fixed_delta, to emulate the old every-tick "
                             "rendering. Do not use for a real collection.")
    parser.add_argument("--signs-out", type=str, default=None,
                        help="Also write traffic-sign and traffic-light labels "
                             "into this directory (labels/ + meta.jsonl).")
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

    shared_dataset = (Path.cwd() / "dataset_v4").resolve()
    output_dir = Path(args.output).resolve()
    if (output_dir == shared_dataset
            and getpass.getuser() != "stud-edem"
            and not args.allow_shared):
        logger.error(
            "refusing to write into the shared dataset_v4; use "
            "--output runs/<user>/dataset or pass --allow-shared"
        )
        sys.exit(2)

    start_time = time.time()
    collect(cfg, args.frames, args.output, args.episode_offset,
            max_ticks=args.max_ticks,
            allow_tick_mismatch=args.allow_tick_mismatch,
            signs_out=args.signs_out)
    elapsed = time.time() - start_time

    logger.info("✅ Finished in %.1f minutes", elapsed / 60)


if __name__ == "__main__":
    main()
