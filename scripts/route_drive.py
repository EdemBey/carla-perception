#!/usr/bin/env python
"""Limited urban autopilot: lane following + AEB + traffic-light rule.

This is the route-level counterpart of ``closed_loop.py``. The car follows the
lane centreline with pure pursuit, keeps the speed the envelope allows, brakes
for obstacles through the same controller, and stops at a red or yellow light
using CARLA's own light actors. The light rule is ground truth on purpose: sign
and light *detection* is a separate model, and this script must be able to run
before that model exists. The report says so.

What is measured, per run: distance, pedestrian and vehicle contacts (by actor
type), red-light violations, false stops (stopped while the road ahead is clear
and no light is red), mean speed, and the minimum gap to a pedestrian.

Usage:
    python scripts/route_drive.py --map Town03 --weather ClearNoon \
        --detector model --model runs/<user>/train/pool_v7.../best.pt \
        --speed 8 --distance-km 1.0 --out runs/<user>/route
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import carla
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from closed_loop import (  # noqa: E402
    CAMERA_TRANSFORM,
    DT,
    FOV,
    HEIGHT,
    WIDTH,
    ego_frame_gap,
    spawn_ego,
    speed_of,
    steer_towards,
)
from carla_utils.paths import run_dir  # noqa: E402
from carla_utils.world_manager import FRICTION_BY_WEATHER, WEATHER_PRESETS  # noqa: E402
from control.braking import (  # noqa: E402
    BrakingConfig,
    BrakingController,
    command_for_decel,
)
from perception.detector import Detector  # noqa: E402
from perception.distance import MonocularDistance  # noqa: E402
from perception.signs import is_stop_sign, light_state  # noqa: E402

RED_STATES = (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow)


def state_name(state) -> str:
    """Traffic-light state as a string, from an enum or a colour rule."""
    return state if isinstance(state, str) else state.name


def is_red(state) -> bool:
    if isinstance(state, str):
        return state in ("red", "yellow")
    return state in RED_STATES


def light_distance(ego: carla.Actor, light: carla.Actor) -> tuple[float, float]:
    """Longitudinal and lateral offset of the light in the ego frame."""
    transform = ego.get_transform()
    forward = transform.get_forward_vector()
    offset = light.get_transform().location - transform.location
    longitudinal = offset.x * forward.x + offset.y * forward.y
    lateral = abs(offset.x * (-forward.y) + offset.y * forward.x)
    return longitudinal, lateral


def nearest_light(ego: carla.Actor, world: carla.World,
                  max_distance_m: float = 60.0,
                  corridor_m: float = 3.5):
    """Closest light ahead in the ego corridor: (distance, actor, state)."""
    best = None
    for light in world.get_actors().filter("traffic.traffic_light*"):
        longitudinal, lateral = light_distance(ego, light)
        if not (0.0 < longitudinal < max_distance_m):
            continue
        if lateral > corridor_m:
            continue
        if best is None or longitudinal < best[0]:
            best = (longitudinal, light, light.get_state())
    return best


def stop_lines(world: carla.World) -> list[tuple[carla.Actor, carla.Location]]:
    """Every light's stop-line points, read once: the lights do not move."""
    return [(light, waypoint.transform.location)
            for light in world.get_actors().filter("traffic.traffic_light*")
            for waypoint in light.get_stop_waypoints()]


def nearest_stop_line(transform: carla.Transform, lines, max_distance_m: float = 60.0,
                      lane_half_width_m: float = 1.75):
    """Closest stop line ahead in the ego's own lane: (distance, light, state)."""
    forward = transform.get_forward_vector()
    best = None
    for light, location in lines:
        offset = location - transform.location
        longitudinal = offset.x * forward.x + offset.y * forward.y
        lateral = abs(offset.x * (-forward.y) + offset.y * forward.x)
        if 0.0 < longitudinal < max_distance_m and lateral <= lane_half_width_m:
            if best is None or longitudinal < best[0]:
                best = (longitudinal, light, light.get_state())
    return best


def ran_red_light(previous: tuple[float, int] | None, current_id: int | None,
                  previous_still_red: bool, speed_mps: float) -> bool:
    """True when the car crosses its own lane's stop line on red.

    previous is (distance, light id) of last tick's nearest own-lane stop line
    (nearest_stop_line). That search only looks ahead, so a crossed line shows
    up as a change of id. CARLA's ego.get_traffic_light() was tried first and
    flags the trigger volumes of crossing approaches inside a junction.
    """
    if previous is None:
        return False
    distance, light_id = previous
    return (distance < 2.0 and current_id != light_id
            and previous_still_red and speed_mps > 0.5)


def light_command(brake_distance: float, speed_mps: float,
                  stop_margin: float) -> tuple[float, bool]:
    """Brake command for a light ahead, and whether to hold the car for it.

    The hold matters more than the brake: at low speed the curve asks for no
    brake at all, and without the flag the speed controller applied throttle
    and crept the car through the red.
    """
    room = max(0.5, brake_distance - stop_margin)
    required = speed_mps * speed_mps / (2.0 * room)
    brake = min(1.0, command_for_decel(required))
    if speed_mps < 1.0 or room <= 0.5:
        brake = 1.0
    return brake, brake_distance < 25.0


def light_brake_distance(light, speed_mps: float) -> float | None:
    """Distance at which to start braking for a red light, or None if green."""
    if light is None:
        return None
    distance, _, state = light
    if state not in RED_STATES:
        return None
    return distance


def _choose_branch(waypoint, candidates):
    """Continue in the same lane; only then take the straightest branch.

    ``next`` returns lane changes and ramp branches as well as the lane
    continuation. Picking the straightest one drove the car through a guardrail
    on Town04 at 13.9 m/s, because an adjacent ramp looked straighter than the
    lane it was already in.
    """
    same_lane = [candidate for candidate in candidates
                 if candidate.lane_id == waypoint.lane_id]
    pool = same_lane or candidates
    forward = waypoint.transform.get_forward_vector()
    return max(pool, key=lambda candidate: (
        candidate.transform.get_forward_vector().x * forward.x
        + candidate.transform.get_forward_vector().y * forward.y))


class Route:
    """A list of lane centrelines ahead, followed with pure pursuit.

    ``steer_towards`` projects one point eight metres ahead onto whatever lane
    is nearest, which cuts corners and, at 14 m/s, leaves the road on the first
    curve. This keeps an explicit route: build it once from the current lane,
    choose the straightest branch at a junction, and extend it when the end is
    near.
    """

    def __init__(self, world: carla.World, start: carla.Location,
                 length_m: float = 3000.0, step_m: float = 2.0) -> None:
        self.world = world
        self.step_m = step_m
        self.points: list[carla.Location] = []
        self.index = 0
        self.last_waypoint = None
        self._build(start, length_m)

    def _build(self, start: carla.Location, length_m: float) -> None:
        waypoint = self.world.get_map().get_waypoint(start, project_to_road=True)
        if waypoint is None:
            raise RuntimeError("cannot project the ego onto a lane")
        self.points.append(waypoint.transform.location)
        forward = waypoint.transform.get_forward_vector()
        for _ in range(int(length_m / self.step_m)):
            candidates = waypoint.next(self.step_m)
            if not candidates:
                break
            waypoint = _choose_branch(waypoint, candidates)
            forward = waypoint.transform.get_forward_vector()
            self.points.append(waypoint.transform.location)
        self.last_waypoint = waypoint

    def _extend(self, length_m: float = 500.0) -> None:
        waypoint = self.last_waypoint
        if waypoint is None:
            return
        forward = waypoint.transform.get_forward_vector()
        added = 0
        while added < int(length_m / self.step_m):
            candidates = waypoint.next(self.step_m)
            if not candidates:
                break
            waypoint = _choose_branch(waypoint, candidates)
            forward = waypoint.transform.get_forward_vector()
            self.points.append(waypoint.transform.location)
            added += 1
        self.last_waypoint = waypoint

    def _nearest_index(self, location: carla.Location) -> int:
        best_index = self.index
        best_distance = float("inf")
        for offset in range(-10, 60):
            index = self.index + offset
            if index < 0 or index >= len(self.points):
                continue
            distance = location.distance(self.points[index])
            if distance < best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def update(self, ego: carla.Actor, lookahead_m: float) -> carla.Location:
        """Advance the route cursor and return the pure-pursuit target."""
        location = ego.get_location()
        self.index = self._nearest_index(location)
        if self.index > len(self.points) - 200:
            self._extend()
        target_index = self.index
        while (target_index + 1 < len(self.points)
               and location.distance(self.points[target_index]) < lookahead_m):
            target_index += 1
        return self.points[target_index]

    def speed_limit(self, speed_mps: float) -> float:
        """Slow down for the sharpest curve in the next 20-60 m."""
        best = 40.0
        for preview in (20.0, 40.0, 60.0):
            index = self.index + int(preview / self.step_m)
            if index + 10 >= len(self.points):
                break
            a = self.points[index]
            b = self.points[index + 5]
            c = self.points[index + 10]
            ab = math.atan2(b.y - a.y, b.x - a.x)
            bc = math.atan2(c.y - b.y, c.x - b.x)
            turn = abs((bc - ab + math.pi) % (2 * math.pi) - math.pi)
            curvature = turn / (5 * self.step_m)
            if curvature > 1e-4:
                best = min(best, math.sqrt(2.0 / curvature))
        return best


class CameraFeed:

    """Keeps the latest RGB frame; the loop runs in synchronous mode."""

    def __init__(self, world: carla.World, ego: carla.Actor) -> None:
        blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", str(WIDTH))
        blueprint.set_attribute("image_size_y", str(HEIGHT))
        blueprint.set_attribute("fov", str(FOV))
        blueprint.set_attribute("sensor_tick", str(DT))
        self.sensor = world.spawn_actor(blueprint, CAMERA_TRANSFORM, attach_to=ego)
        self.frame: np.ndarray | None = None
        self.frame_id = -1
        self.sensor.listen(self._on_image)

    def _on_image(self, image) -> None:
        self.frame = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
            (HEIGHT, WIDTH, 4))[:, :, :3]
        self.frame_id = image.frame

    def close(self) -> None:
        try:
            self.sensor.stop()
            self.sensor.destroy()
        except Exception:  # noqa: BLE001
            pass


def walker_crossing(ego: carla.Actor, location: carla.Location,
                    min_ahead_m: float = 20.0, max_ahead_m: float = 60.0,
                    max_lateral_m: float = 8.0,
                    cross_m: float = 8.0) -> carla.Location | None:
    """Destination that makes a walker cross the ego's path, or None if the
    point is not on the road ahead.

    Random navigation destinations never crossed the lane in 3 km, so the
    destination is mirrored across the ego's heading instead.
    """
    transform = ego.get_transform()
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()
    offset = location - transform.location
    longitudinal = offset.x * forward.x + offset.y * forward.y
    lateral = offset.x * right.x + offset.y * right.y
    if not min_ahead_m <= longitudinal <= max_ahead_m:
        return None
    if abs(lateral) > max_lateral_m:
        return None
    side = -cross_m if lateral > 0 else cross_m
    return carla.Location(
        x=transform.location.x + forward.x * longitudinal + right.x * side,
        y=transform.location.y + forward.y * longitudinal + right.y * side,
        z=location.z)


def spawn_npcs(world: carla.World, traffic_manager, ego: carla.Actor,
               args) -> tuple[list, list, list]:
    """NPC vehicles on autopilot and walking pedestrians with AI controllers."""
    import random

    vehicles = []
    points = [point for point in world.get_map().get_spawn_points()
              if point.location.distance(ego.get_location()) > 10.0]
    random.shuffle(points)
    vehicle_blueprints = [
        blueprint for blueprint in world.get_blueprint_library().filter("vehicle.*")
        if int(blueprint.get_attribute("number_of_wheels")) == 4
    ]
    for point in points[:args.vehicles]:
        vehicle = world.try_spawn_actor(random.choice(vehicle_blueprints), point)
        if vehicle is not None:
            vehicle.set_autopilot(True, traffic_manager.get_port())
            vehicles.append(vehicle)

    walkers = []
    controllers = []
    walker_blueprints = list(
        world.get_blueprint_library().filter("walker.pedestrian.*"))
    controller_blueprint = world.get_blueprint_library().find(
        "controller.ai.walker")
    attempts = 0
    while len(walkers) < args.walkers and attempts < args.walkers * 20:
        attempts += 1
        location = world.get_random_location_from_navigation()
        if location is None:
            continue
        destination = walker_crossing(ego, location)
        if destination is None:
            continue
        walker = world.try_spawn_actor(
            random.choice(walker_blueprints), carla.Transform(location))
        if walker is None:
            continue
        controller = world.spawn_actor(
            controller_blueprint, carla.Transform(), attach_to=walker)
        controller.start()
        controller.go_to_location(destination)
        controller.set_max_speed(1.4)
        walkers.append(walker)
        controllers.append(controller)
    return vehicles, walkers, controllers


FOCAL_PX = WIDTH / (2.0 * math.tan(math.radians(FOV) / 2.0))


def box_distance(box, prior_height_m: float) -> float:
    """Monocular range from the box height and a class height prior."""
    height_px = max(1.0, box.y2 - box.y1)
    return FOCAL_PX * prior_height_m / height_px


def box_lateral(box, distance_m: float) -> float:
    centre = (box.x1 + box.x2) / 2.0
    return (centre - WIDTH / 2.0) * distance_m / FOCAL_PX


def detected_lights(frame, boxes):
    """Nearest detected traffic light in the corridor: (distance, box, state)."""
    best = None
    for box in boxes:
        if box.class_id != 1:
            continue
        distance = box_distance(box, 0.8)
        lateral = box_lateral(box, distance)
        if abs(lateral) > 3.5 or not (0.0 < distance < 45.0):
            continue
        state = light_state(frame, box)
        if best is None or distance < best[0]:
            best = (distance, None, state)
    return best


def stop_sign_ahead(frame, boxes) -> bool:
    for box in boxes:
        if box.class_id != 0:
            continue
        distance = box_distance(box, 0.7)
        lateral = box_lateral(box, distance)
        if abs(lateral) > 3.0 or not (0.0 < distance < 15.0):
            continue
        if is_stop_sign(frame, box):
            return True
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route-level autopilot in CARLA")
    parser.add_argument("--map", default="Town03")
    parser.add_argument("--weather", default="ClearNoon")
    parser.add_argument("--speed", type=float, default=8.0,
                        help="Target speed, m/s")
    parser.add_argument("--distance-km", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=1200.0)
    parser.add_argument("--detector", choices=("oracle", "model"), default="model")
    parser.add_argument("--model", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-lights", action="store_true",
                        help="Disable the traffic-light rule (control arm)")
    parser.add_argument("--light-source", choices=("ground-truth", "detector"),
                        default="ground-truth",
                        help="Where the light state comes from")
    parser.add_argument("--stop-signs", action="store_true",
                        help="Stop at detected red-octagon stop signs")
    parser.add_argument("--signs-model", default=None,
                        help="Second detector for signs and lights")
    parser.add_argument("--signs-imgsz", type=int, default=640)
    parser.add_argument("--lookahead", type=float, default=8.0,
                        help="pure-pursuit lookahead, m; raise it at speed")
    parser.add_argument("--vehicles", type=int, default=25,
                        help="NPC vehicles to spawn")
    parser.add_argument("--walkers", type=int, default=35,
                        help="NPC pedestrians to spawn ahead of the ego")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.detector == "model" and not args.model:
        raise SystemExit("--detector model requires --model")

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(20.0)
    world = client.load_world(args.map)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    world.apply_settings(settings)
    world.set_weather(WEATHER_PRESETS[args.weather])

    traffic_manager = None
    for port in range(8000, 8050):
        try:
            traffic_manager = client.get_trafficmanager(port)
            break
        except RuntimeError:
            continue
    if traffic_manager is None:
        raise SystemExit("no free Traffic Manager port")
    traffic_manager.set_synchronous_mode(True)

    ego, _ = spawn_ego(world, world.get_blueprint_library(), args.seed,
                       straight_for_m=150.0)
    ego.set_autopilot(False)

    npc_vehicles, npc_walkers, walker_controllers = spawn_npcs(
        world, traffic_manager, ego, args)
    route = Route(world, ego.get_location())
    lines = stop_lines(world)
    stop_margin = 1.0 if args.light_source == "ground-truth" else 3.0
    world.tick()
    camera = CameraFeed(world, ego)
    collisions: list[dict] = []
    collision_sensor = world.get_blueprint_library().find(
        "sensor.other.collision")

    def on_collision(event) -> None:
        actor = event.other_actor
        collisions.append({
            "type": actor.type_id if actor is not None else "unknown",
            "frame": event.frame,
        })

    collision_listener = world.spawn_actor(
        collision_sensor, carla.Transform(), attach_to=ego)
    collision_listener.listen(on_collision)

    distance_estimator = MonocularDistance.from_fov(WIDTH, 90.0)
    controller = BrakingController(
        distance_estimator,
        BrakingConfig(policy="envelope", max_speed_mps=args.speed,
                      ),
    )
    signs_detector = None
    if args.signs_model:
        signs_detector = Detector(args.signs_model,
                                  device=args.device.split(":")[-1],
                                  confidence=0.45,
                                  image_size=args.signs_imgsz)

    model_detector = None
    annotator = None
    if args.detector == "model":
        model_detector = Detector(args.model, device=args.device.split(":")[-1],
                                  confidence=0.45, image_size=args.imgsz)
    else:
        from carla_utils.annotation_projection import ProjectionAnnotator

        annotator = ProjectionAnnotator(world, WIDTH, HEIGHT, FOV, min_area=100.0)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = (Path(args.out) if args.out
               else run_dir(f"route_{args.map}_{args.weather}_{stamp}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    decisions = (out_dir / "decisions.csv").open("w")
    decisions.write(
        "t,speed,throttle,brake,state,light_m,light_state,n_boxes,ttc\n")

    distance_m = 0.0
    min_pedestrian_gap = None
    red_violations: set[int] = set()
    false_stops = 0
    stopped_since = None
    passed_green = 0
    pedestrian_contacts = 0
    vehicle_contacts = 0
    scene_contacts = 0
    light_ids_seen: dict[int, str] = {}
    contacts_seen = 0
    last_contact_sim: float | None = None
    stuck_since: float | None = None
    stop_sign_until = 0.0
    stop_sign_cooldown = 0.0
    stop_sign_stops = 0
    previous_line = None
    light_visible_time = None
    light_detected_time = None
    outcome = "completed"
    events = (out_dir / "events.jsonl").open("w")

    start = time.time()
    sim_start = world.get_snapshot().timestamp.elapsed_seconds
    last_light = None
    try:
        while True:
            world.tick()
            sim_time = world.get_snapshot().timestamp.elapsed_seconds
            elapsed = sim_time - sim_start
            if elapsed > args.max_seconds or distance_m >= args.distance_km * 1000.0:
                break
            speed = speed_of(ego)
            distance_m += speed * DT

            if camera.frame is None:
                continue
            if args.detector == "model":
                boxes = model_detector.detect(camera.frame)
            else:
                projected = annotator.extract(camera=camera.sensor, ego_id=ego.id)
                from perception.types import Box

                boxes = [Box(b.x_min, b.y_min, b.x_max, b.y_max, 1.0, b.class_id)
                         for b in projected]

            command = controller.update(
                detections=boxes,
                speed_mps=speed,
                now_ms=elapsed * 1000.0,
                visibility_m=None,
            )
            throttle, brake = command.throttle, command.brake

            sign_boxes = (signs_detector.detect(camera.frame)
                          if signs_detector is not None else [])
            detected = None
            stop_sign = False
            if args.light_source == "detector" or args.stop_signs:
                detected = detected_lights(camera.frame, sign_boxes)
                if detected is not None and light_detected_time is None:
                    light_detected_time = elapsed
                if args.stop_signs:
                    stop_sign = stop_sign_ahead(camera.frame, sign_boxes)

            # Violations are judged on the simulator's lights whatever the
            # brake listens to, so a detector that misses a red still counts.
            red_hold = False
            own_line = nearest_stop_line(ego.get_transform(), lines)
            own_id = None if own_line is None else own_line[1].id
            if previous_line is not None and ran_red_light(
                    (previous_line[0], previous_line[1].id), own_id,
                    is_red(previous_line[1].get_state()), speed):
                red_violations.add(previous_line[1].id)
                events.write(json.dumps({"t": round(elapsed, 2), "event": "red_light_violation",
                                         "light": previous_line[1].id,
                                         "speed": round(speed, 2)}) + "\n")
            previous_line = own_line
            if args.no_lights:
                light = None
            elif args.light_source == "detector":
                light = detected
            else:
                light = own_line
            light_m = None if light is None else round(light[0], 2)
            if (light_m is not None and light_m <= 50.0
                    and light_visible_time is None):
                light_visible_time = elapsed
            light_state = None if light is None else state_name(light[2])
            if light is not None:
                if light[1] is not None:
                    light_ids_seen[light[1].id] = light[2].name
                last_light = light
                brake_distance = light_brake_distance(light, speed)
                if brake_distance is not None:
                    # Ground truth gives the stop line; the detector only sees
                    # the pole, which stands past the line, hence the margins.
                    light_brake, hold = light_command(brake_distance, speed, stop_margin)
                    brake = max(brake, light_brake)
                    if hold:
                        throttle = 0.0
                        red_hold = True

            if stop_sign and elapsed > stop_sign_cooldown:
                stop_sign_until = elapsed + 3.0
                stop_sign_cooldown = elapsed + 10.0
                stop_sign_stops += 1
            if elapsed < stop_sign_until:
                throttle, brake = 0.0, 1.0

            # A vehicle in the blind zone is invisible to the camera but the
            # collision sensor still sees it. Latch a full stop for two seconds
            # after every contact instead of throttling into it forever.
            if len(collisions) > contacts_seen:
                for event in collisions[contacts_seen:]:
                    events.write(json.dumps(event) + "\n")
                contacts_seen = len(collisions)
                last_contact_sim = elapsed
            if last_contact_sim is not None and elapsed - last_contact_sim < 2.0:
                throttle, brake = 0.0, 1.0

            # Throttling against an immovable object: stop the run instead of
            # spinning the wheels for minutes.
            if throttle > 0.2 and speed < 0.3:
                if stuck_since is None:
                    stuck_since = elapsed
                elif elapsed - stuck_since > 3.0:
                    outcome = "stuck"
                    break
            else:
                stuck_since = None

            lookahead = max(args.lookahead, 0.7 * speed)
            target = route.update(ego, lookahead)
            transform = ego.get_transform()
            forward = transform.get_forward_vector()
            offset = target - transform.location
            cross = forward.x * offset.y - forward.y * offset.x
            dot = forward.x * offset.x + forward.y * offset.y
            angle = math.atan2(cross, dot)
            steer = max(-1.0, min(1.0, 1.8 * angle))

            # Hold the requested speed with a P controller, and slow for the
            # curvature ahead. The braking policy still overrides when it sees
            # an obstacle or a red light.
            curve_limit = route.speed_limit(speed)
            target_speed = min(args.speed, curve_limit)
            # A weak light brake near the line must not hand control back to
            # the speed controller: that applied full throttle and crept the
            # car through the red.
            if brake < 0.05 and not red_hold:
                if speed < target_speed - 0.4:
                    throttle = min(1.0, 0.45 + 0.25 * (target_speed - speed))
                elif speed > target_speed + 0.6:
                    throttle = 0.0
                    brake = min(0.35, 0.08 * (speed - target_speed))
                else:
                    throttle = 0.45
            ego.apply_control(carla.VehicleControl(
                throttle=max(0.0, min(1.0, throttle)),
                brake=max(0.0, min(1.0, brake)),
                steer=steer,
            ))

            # Nearest pedestrian gap
            for actor in world.get_actors().filter("walker.pedestrian*"):
                longitudinal, lateral = ego_frame_gap(ego, actor)
                if longitudinal is None or longitudinal <= 0 or abs(lateral) > 4.0:
                    continue
                gap = longitudinal - 2.35  # camera to bumper offset
                if min_pedestrian_gap is None or gap < min_pedestrian_gap:
                    min_pedestrian_gap = gap

            if speed < 0.1:
                if stopped_since is None:
                    stopped_since = elapsed
            else:
                if stopped_since is not None:
                    if (elapsed - stopped_since > 1.5 and light is None
                            and not boxes):
                        false_stops += 1
                    stopped_since = None

            decisions.write(
                f"{elapsed:.2f},{speed:.2f},{throttle:.2f},{brake:.2f},"
                f"{command.state},{light_m},{light_state},{len(boxes)},"
                f"{command.ttc_s if command.ttc_s is not None else -1:.2f}\n")
    finally:
        decisions.close()
        camera.close()
        try:
            collision_listener.stop()
            collision_listener.destroy()
        except Exception:  # noqa: BLE001
            pass
        events.close()
        # One contact episode is a run of events less than a second apart; the
        # sensor fires every tick while two cars touch.
        last_time: dict[str, float] = {}
        for event in collisions:
            kind = event["type"]
            if kind.startswith("walker."):
                bucket = "pedestrian"
            elif kind.startswith("vehicle."):
                bucket = "vehicle"
            else:
                bucket = "scene"
            moment = event["frame"] / 20.0
            if moment - last_time.get(bucket, -10.0) > 1.0:
                if bucket == "pedestrian":
                    pedestrian_contacts += 1
                elif bucket == "vehicle":
                    vehicle_contacts += 1
                else:
                    scene_contacts += 1
            last_time[bucket] = moment
        # The launcher stops the server after the run, so there is nothing to
        # destroy here; calling destroy on a walker whose controller already
        # went away aborts the client with a C++ exception.
        for controller in walker_controllers:
            try:
                controller.stop()
            except Exception:  # noqa: BLE001
                pass
        try:
            settings.synchronous_mode = False
            world.apply_settings(settings)
        except Exception:  # noqa: BLE001
            pass

    summary = {
        "map": args.map,
        "weather": args.weather,
        "speed_target_mps": args.speed,
        "detector": args.detector,
        "model": args.model,
        "lights": not args.no_lights,
        "distance_km": round(distance_m / 1000.0, 3),
        "sim_seconds": round(elapsed, 1),
        "wall_seconds": round(time.time() - start, 1),
        "pedestrian_contacts": pedestrian_contacts,
        "vehicle_contacts": vehicle_contacts,
        "scene_contacts": scene_contacts,
        "red_light_violations": len(red_violations),
        "false_stops": false_stops,
        "min_pedestrian_gap_m": None if min_pedestrian_gap is None
        else round(min_pedestrian_gap, 2),
        "lights_seen": len(light_ids_seen),
        "light_source": args.light_source,
        "stop_sign_stops": stop_sign_stops,
        "light_visible_time_s": (None if light_visible_time is None
                                 else round(light_visible_time, 2)),
        "light_detected_time_s": (None if light_detected_time is None
                                  else round(light_detected_time, 2)),
        "light_recognition_delay_s": (
            None if light_visible_time is None or light_detected_time is None
            else round(light_detected_time - light_visible_time, 2)),
        "outcome": outcome,
        "out": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
