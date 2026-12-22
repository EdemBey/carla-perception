#!/usr/bin/env python
"""Render a few crisp frames per weather, for illustration only.

The collected datasets were recorded with CARLA's default 1/60 s shutter and
OpenCV's 4:2:0 JPEG, so moving objects are smeared and coloured edges bleed.
This script renders the same weathers with a 1/200 s shutter (the automatic
exposure compensates for it), and writes lossless PNG.

The scene is arranged around the ego so that there is something to look at:
vehicles are spawned at the spawn points nearest to the ego and pedestrians on
the sidewalks within 30 m.

These frames are **not** training data and must not be mixed into a dataset.

    carla job render_gallery --weather HardRain --map Town05
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.world_manager import WEATHER_PRESETS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather", required=True)
    parser.add_argument("--map", default="Town01")
    parser.add_argument("--out", default="data/datasets/gallery")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=90)
    parser.add_argument("--spacing", type=int, default=20)
    parser.add_argument("--vehicles", type=int, default=10)
    parser.add_argument("--walkers", type=int, default=12)
    parser.add_argument("--shutter", type=float, default=200.0)
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def dense_spawn_point(world: carla.World) -> carla.Transform:
    """The spawn point with the most neighbours: that is a town centre."""
    points = list(world.get_map().get_spawn_points())
    best = points[0]
    best_score = -1
    for point in points:
        score = sum(1 for other in points
                    if other.location.distance(point.location) < 70.0)
        if score > best_score:
            best, best_score = point, score
    return best


def spawn_vehicles(world: carla.World, library: carla.BlueprintLibrary,
                   ego_location: carla.Location, count: int,
                   rng: random.Random) -> list[carla.Actor]:
    points = sorted(world.get_map().get_spawn_points(),
                    key=lambda p: p.location.distance(ego_location))
    actors: list[carla.Actor] = []
    for point in points:
        if len(actors) >= count:
            break
        if point.location.distance(ego_location) < 6.0:
            continue
        blueprint = rng.choice(list(library.filter("vehicle.*")))
        vehicle = world.try_spawn_actor(blueprint, point)
        if vehicle is None:
            continue
        vehicle.set_autopilot(True)
        actors.append(vehicle)
    return actors


def sidewalk_spots(world: carla.World, ego_location: carla.Location,
                   count: int, rng: random.Random) -> list[carla.Location]:
    map_object = world.get_map()
    spots: list[carla.Location] = []
    for _ in range(count * 40):
        if len(spots) >= count:
            break
        angle = rng.uniform(0.0, 2.0 * math.pi)
        distance = rng.uniform(8.0, 30.0)
        target = ego_location + carla.Location(
            x=distance * math.cos(angle), y=distance * math.sin(angle))
        waypoint = map_object.get_waypoint(
            target, project_to_road=True,
            lane_type=carla.LaneType.Sidewalk)
        if waypoint is None:
            continue
        location = waypoint.transform.location
        if location.distance(ego_location) > 32.0:
            continue
        spots.append(location)
    return spots


def spawn_walkers(world: carla.World, library: carla.BlueprintLibrary,
                  ego_location: carla.Location, count: int,
                  rng: random.Random) -> list[carla.Actor]:
    actors: list[carla.Actor] = []
    controller_bp = library.find("controller.ai.walker")
    for location in sidewalk_spots(world, ego_location, count, rng):
        blueprint = rng.choice(list(library.filter("walker.pedestrian.*")))
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")
        walker = world.try_spawn_actor(blueprint,
                                       carla.Transform(location))
        if walker is None:
            continue
        controller = world.spawn_actor(controller_bp, carla.Transform(),
                                       attach_to=walker)
        controller.start()
        controller.set_max_speed(0.8)
        actors.extend([walker, controller])
    return actors



def spawn_ahead(world: carla.World, library: carla.BlueprintLibrary,
                ego: carla.Actor, vehicles: int, walkers: int,
                rng: random.Random) -> list[carla.Actor]:
    """Put a few actors in the camera's view, on the ego's own lane."""
    map_object = world.get_map()
    waypoint = map_object.get_waypoint(ego.get_location())
    actors: list[carla.Actor] = []
    for index, distance in enumerate((16.0, 24.0, 33.0, 44.0)[:vehicles]):
        following = waypoint.next(distance)
        if not following:
            continue
        blueprint = rng.choice(list(library.filter("vehicle.*")))
        vehicle = world.try_spawn_actor(blueprint, following[0].transform)
        if vehicle is None:
            continue
        vehicle.set_autopilot(True)
        actors.append(vehicle)
    controller_bp = library.find("controller.ai.walker")
    for distance in (9.0, 13.0, 18.0, 24.0, 31.0, 39.0)[:walkers]:
        following = waypoint.next(distance)
        if not following:
            continue
        transform = following[0].transform
        forward = transform.get_forward_vector()
        right = carla.Vector3D(x=-forward.y, y=forward.x, z=0.0)
        target = transform.location + right * 3.6
        pavement = map_object.get_waypoint(
            target, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
        if pavement is None:
            continue
        blueprint = rng.choice(list(library.filter("walker.pedestrian.*")))
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")
        walker = world.try_spawn_actor(
            blueprint, carla.Transform(pavement.transform.location))
        if walker is None:
            continue
        controller = world.spawn_actor(controller_bp, carla.Transform(),
                                       attach_to=walker)
        controller.start()
        controller.set_max_speed(0.7)
        actors.extend([walker, controller])
    return actors


def main() -> int:
    args = parse_args()
    out = Path(args.out) / args.weather
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    client = carla.Client("localhost", 2000)
    client.set_timeout(120.0)
    # A previous run may have left the world synchronous; load_world would then
    # wait for a tick that never comes.
    current = client.get_world()
    settings = current.get_settings()
    if settings.synchronous_mode:
        settings.synchronous_mode = False
        current.apply_settings(settings)
    world = client.load_world(args.map)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    world.set_weather(WEATHER_PRESETS[args.weather])

    library = world.get_blueprint_library()
    spawn = dense_spawn_point(world)
    ego = world.try_spawn_actor(library.find("vehicle.tesla.model3"), spawn)
    if ego is None:
        print("no free spawn point for the ego", file=sys.stderr)
        return 1

    camera_bp = library.find("sensor.camera.rgb")
    camera_bp.set_attribute("image_size_x", "1280")
    camera_bp.set_attribute("image_size_y", "720")
    camera_bp.set_attribute("fov", "90")
    camera_bp.set_attribute("shutter_speed", str(args.shutter))
    camera_bp.set_attribute("exposure_compensation", str(args.exposure))
    camera = world.spawn_actor(camera_bp, carla.Transform(
        carla.Location(x=1.5, z=2.4)), attach_to=ego)

    frames: list[carla.Image] = []

    def on_frame(image: carla.Image) -> None:
        frames.clear()
        frames.append(image)

    camera.listen(on_frame)

    actors = spawn_vehicles(world, library, ego.get_location(),
                            args.vehicles, rng)
    actors += spawn_walkers(world, library, ego.get_location(),
                            args.walkers, rng)

    saved = 0
    try:
        for _ in range(args.warmup):
            world.tick()
        actors.extend(spawn_ahead(world, library, ego, 4, 6, rng))
        for _ in range(8):
            world.tick()
        for index in range(args.frames):
            for _ in range(args.spacing if index else 1):
                world.tick()
            if not frames:
                continue
            path = out / f"{index + 1:02d}_{args.map}_{args.weather}.png"
            frames[-1].save_to_disk(str(path))
            saved += 1
            print(f"saved {path}")
    finally:
        camera.stop()
        camera.destroy()
        for actor in actors:
            try:
                if actor.type_id.startswith("controller."):
                    actor.stop()
                actor.destroy()
            except RuntimeError:
                pass
        ego.destroy()
    print(f"{args.weather} {args.map}: {saved} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
