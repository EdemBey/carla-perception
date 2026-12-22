"""
world_manager.py - Management of the CARLA simulation world.

Responsibilities:
- Connecting to the server
- Loading maps
- Spawning NPCs (pedestrians + vehicles)
- Managing weather
- Spawning ego-vehicle with Autopilot
"""

from __future__ import annotations

import logging
import math
import random
import time
from typing import Optional

import carla

from .npc_profiles import apply_profile, choose_profile

logger = logging.getLogger(__name__)


# Mapping of string presets to carla.WeatherParameters.
# The report's four presets are implemented explicitly, because CARLA has no
# DenseFog preset and the built-in wet presets do not model road glare.
WEATHER_PRESETS: dict[str, carla.WeatherParameters] = {
    "ClearNoon": carla.WeatherParameters.ClearNoon,
    "ClearSunset": carla.WeatherParameters.ClearSunset,
    "CloudySunset": carla.WeatherParameters.CloudySunset,
    "WetNoon": carla.WeatherParameters.WetNoon,
    "WetCloudySunset": carla.WeatherParameters.WetCloudySunset,
    "HardRainNoon": carla.WeatherParameters.HardRainNoon,
    "SoftRainNoon": carla.WeatherParameters.SoftRainNoon,
    "MidRainyNoon": carla.WeatherParameters.MidRainyNoon,
    "ClearNight": carla.WeatherParameters.ClearNight,
    "CloudyNight": carla.WeatherParameters.CloudyNight,
    "WetNight": carla.WeatherParameters.WetNight,
    "HardRainNight": carla.WeatherParameters.HardRainNight,
    # Report presets
    "WetSunset": carla.WeatherParameters(
        cloudiness=60.0,
        precipitation=20.0,
        precipitation_deposits=60.0,
        wetness=80.0,
        sun_altitude_angle=15.0,
        sun_azimuth_angle=0.0,
        wind_intensity=30.0,
    ),
    "HardRain": carla.WeatherParameters(
        cloudiness=90.0,
        precipitation=90.0,
        precipitation_deposits=100.0,
        wetness=100.0,
        sun_altitude_angle=45.0,
        wind_intensity=60.0,
    ),
    "DenseFog": carla.WeatherParameters(
        cloudiness=70.0,
        precipitation=0.0,
        precipitation_deposits=20.0,
        wetness=20.0,
        fog_density=90.0,
        fog_distance=12.0,
        fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    # The same fog at three longer distances, for the visibility sweep: the
    # density is fixed and only the distance at which it saturates moves.
    "Fog10": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=90.0, fog_distance=10.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    "Fog15": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=90.0, fog_distance=15.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    "Fog20": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=90.0, fog_distance=20.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    "Fog30": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=90.0, fog_distance=30.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    # Density ladder at a fixed saturation distance, for the fog sweep. The
    # distance alone does not change how thick the fog is near the car, so the
    # ladder moves the density and keeps the distance.
    "FogD0": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=0.0, fog_distance=40.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    "FogD30": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=30.0, fog_distance=40.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    "FogD60": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=60.0, fog_distance=40.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    "FogD90": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=90.0, fog_distance=40.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
    "Fog60": carla.WeatherParameters(
        cloudiness=70.0, precipitation=0.0, precipitation_deposits=20.0,
        wetness=20.0, fog_density=90.0, fog_distance=60.0, fog_falloff=0.2,
        sun_altitude_angle=30.0,
    ),
}

# Tire friction per preset. CARLA's tire_friction is not the physical mu used in
# the report: the default is 2.0. Values here are relative (dry = default).
FRICTION_BY_WEATHER: dict[str, float] = {
    "ClearNoon": 2.0,
    "ClearSunset": 2.0,
    "CloudySunset": 2.0,
    "WetSunset": 1.3,
    "HardRain": 1.0,
    "DenseFog": 1.6,
    "Fog10": 1.6,
    "Fog15": 1.6,
    "Fog20": 1.6,
    "Fog30": 1.6,
    "Fog60": 1.6,
    "FogD0": 1.6,
    "FogD30": 1.6,
    "FogD60": 1.6,
    "FogD90": 1.6,
}
DEFAULT_FRICTION = 2.0


class WorldManager:
    """Manages the CARLA world: maps, weather, NPCs, ego-vehicle."""

    def __init__(self, host: str, port: int, timeout: float = 20.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout

        self.client: Optional[carla.Client] = None
        self.world: Optional[carla.World] = None
        self.traffic_manager: Optional[carla.TrafficManager] = None

        self._npc_vehicles: list[carla.Actor] = []
        self._npc_walkers: list[carla.Actor] = []
        self._npc_cyclists: list[carla.Actor] = []
        self._npc_motorcycles: list[carla.Actor] = []
        self._walker_controllers: list[carla.Actor] = []
        self._ego_vehicle: Optional[carla.Actor] = None
        self._friction: float = DEFAULT_FRICTION
        self.npc_profile_records: list[dict] = []

    # ── Connection ───────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Connects to the CARLA server."""
        logger.info("Connecting to CARLA at %s:%d ...", self.host, self.port)
        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(self.timeout)

        server_ver = self.client.get_server_version()
        client_ver = self.client.get_client_version()
        logger.info("Server: %s | Client: %s", server_ver, client_ver)

        if server_ver != client_ver:
            logger.warning(
                "Version mismatch: server=%s client=%s. "
                "You may experience connection issues.",
                server_ver,
                client_ver,
            )

        # Attempt to start TrafficManager on available ports (8000 to 8050)
        for port in range(8000, 8050):
            try:
                self.traffic_manager = self.client.get_trafficmanager(port)
                self.tm_port = port
                break
            except RuntimeError as e:
                if "bind error" in str(e):
                    continue
                raise
        else:
            raise RuntimeError("Failed to find an available port for TrafficManager (8000-8050)")
            
        self.traffic_manager.set_global_distance_to_leading_vehicle(3.0)
        self.traffic_manager.global_percentage_speed_difference(30.0)
        self.traffic_manager.set_respawn_dormant_vehicles(True)
        self.traffic_manager.set_random_device_seed(42)

        # Keep a handle on the current world: settings must be applied to it
        # before a map is loaded (determinism requirement).
        self.world = self.client.get_world()

    # ── Maps ─────────────────────────────────────────────────────────────────

    def load_map(self, map_name: str) -> None:
        """Loads a specific map in synchronous mode.

        Settings are applied before the map is loaded and the load keeps them
        (`reset_settings=False`). Doing it the other way round (load, then
        enable sync) breaks determinism from the first tick.
        """
        logger.info("Loading map: %s", map_name)

        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 20 FPS simulation
        self.world.apply_settings(settings)

        self.world = self.client.load_world(map_name, reset_settings=False)

        self.traffic_manager.set_synchronous_mode(True)
        logger.info("Map loaded: %s", map_name)

    def load_random_map(self, maps: list[str]) -> str:
        """Loads a random map from the provided list."""
        chosen = random.choice(maps)
        self.load_map(chosen)
        return chosen

    # ── Weather ──────────────────────────────────────────────────────────────

    def set_weather(self, weather_name: str) -> None:
        """Sets the weather by preset name."""
        if weather_name not in WEATHER_PRESETS:
            raise ValueError(
                f"Unknown weather preset: {weather_name!r}. "
                f"Available: {list(WEATHER_PRESETS)}"
            )
        self.world.set_weather(WEATHER_PRESETS[weather_name])
        self._friction = FRICTION_BY_WEATHER.get(weather_name, DEFAULT_FRICTION)
        logger.info("Weather: %s (tire friction %.2f)", weather_name, self._friction)
        logger.debug("Weather set to: %s", weather_name)

    def set_random_weather(self, weather_list: list[str]) -> str:
        """Sets random weather from the provided list."""
        chosen = random.choice(weather_list)
        self.set_weather(chosen)
        return chosen

    def apply_friction(self) -> None:
        """Applies the current weather's tire friction to every vehicle.

        CARLA keeps physics changes only for the running episode, so this has to
        be called after spawning, for each episode.
        """
        friction = getattr(self, "_friction", DEFAULT_FRICTION)
        count = 0
        for actor in self.world.get_actors().filter("vehicle.*"):
            try:
                physics = actor.get_physics_control()
                for wheel in physics.wheels:
                    wheel.tire_friction = friction
                actor.apply_physics_control(physics)
                count += 1
            except RuntimeError:
                continue
        logger.info("Tire friction %.2f applied to %d vehicles", friction, count)

    # ── NPC Vehicles ─────────────────────────────────────────────────────────

    def spawn_npc_vehicles(self, count: int, profile_mix: str | None = None) -> int:
        """Spawns NPC vehicles with Autopilot enabled. Returns the actual number spawned.

        When `profile_mix` is given, each vehicle is assigned a behavioural
        profile (cautious / normal / aggressive / mixed). The assignment is kept
        in `self.npc_profile_records` so a run can be audited afterwards.
        """
        bp_lib = self.world.get_blueprint_library()
        vehicle_bps = bp_lib.filter("vehicle.*")
        
        # Keep only 4-wheeled vehicles (bicycles and motorcycles often fall over)
        vehicle_bps = [bp for bp in vehicle_bps if int(bp.get_attribute('number_of_wheels')) == 4]
        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        spawned = 0
        batch = []
        for i, sp in enumerate(spawn_points[:count]):
            bp = random.choice(vehicle_bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            batch.append(carla.command.SpawnActor(bp, sp))

        responses = self.client.apply_batch_sync(batch, True)
        for resp in responses:
            if not resp.error:
                actor = self.world.get_actor(resp.actor_id)
                if actor is not None:
                    actor.set_autopilot(True, self.tm_port)
                    if profile_mix and profile_mix != "none":
                        profile = choose_profile(profile_mix, random)
                        apply_profile(self.traffic_manager, actor, profile)
                        self.npc_profile_records.append({
                            "actor_id": actor.id,
                            "profile": profile.as_dict(),
                        })
                    # Turn on headlights (LowBeam and Position)
                    actor.set_light_state(carla.VehicleLightState(
                        carla.VehicleLightState.LowBeam | carla.VehicleLightState.Position
                    ))
                    self._npc_vehicles.append(actor)
                    spawned += 1
            else:
                logger.debug("NPC vehicle spawn failed: %s", resp.error)

        logger.info("NPC vehicles spawned: %d/%d", spawned, count)
        return spawned

    # ── NPC Motorcycles ──────────────────────────────────────────────────────

    def spawn_npc_motorcycles(self, count: int) -> int:
        """Spawns motorcycles with autopilot (the 'motorcycle' class)."""
        if count <= 0:
            return 0

        bp_lib = self.world.get_blueprint_library()
        motorcycle_ids = [
            "vehicle.yamaha.yzf",
            "vehicle.kawasaki.ninja",
            "vehicle.harley-davidson.low_rider",
            "vehicle.vespa.zx125",
        ]
        blueprints = [bp_lib.find(bike_id) for bike_id in motorcycle_ids]

        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        spawned = 0
        for i, spawn_point in enumerate(spawn_points[:count]):
            blueprint = blueprints[i % len(blueprints)]
            actor = self.world.try_spawn_actor(blueprint, spawn_point)
            if actor is None:
                continue
            actor.set_autopilot(True, self.tm_port)
            self._npc_motorcycles.append(actor)
            spawned += 1

        logger.info("NPC motorcycles spawned: %d/%d", spawned, count)
        return spawned

    # ── NPC Cyclists ─────────────────────────────────────────────────────────

    def spawn_npc_cyclists(self, count: int) -> int:
        """Spawns bicycles with autopilot. They are the 'cyclist' class."""
        if count <= 0:
            return 0

        bp_lib = self.world.get_blueprint_library()
        bicycle_ids = [
            "vehicle.diamondback.century",
            "vehicle.gazelle.omafiets",
            "vehicle.bh.crossbike",
        ]
        blueprints = [bp_lib.find(bike_id) for bike_id in bicycle_ids]

        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        spawned = 0
        for i, spawn_point in enumerate(spawn_points[:count]):
            blueprint = blueprints[i % len(blueprints)]
            actor = self.world.try_spawn_actor(blueprint, spawn_point)
            if actor is None:
                continue
            actor.set_autopilot(True, self.tm_port)
            self._npc_cyclists.append(actor)
            spawned += 1

        logger.info("NPC cyclists spawned: %d/%d", spawned, count)
        return spawned

    # ── Pedestrians on the ego route ─────────────────────────────────────────

    def spawn_pedestrians_ahead(self, count: int, min_distance: float = 12.0,
                                max_distance: float = 45.0,
                                child_ratio: float = 0.3) -> int:
        """Disabled: this spawner segfaulted the Python client.

        It called ``get_waypoint(..., LaneType.Sidewalk)`` and spawned walkers
        plus controllers in the same tick. On Town01, Town03 and Town04 the
        client crashed with SIGSEGV right after ``spawn_npc_walkers``, before
        the first frame. Use ``spawn_npc_walkers(..., ahead_distance=...)``
        instead: it is stable and places walkers near the forward path.
        """
        if count > 0:
            logger.warning(
                "spawn_pedestrians_ahead is disabled (client segfault); "
                "use npc_pedestrians with pedestrian_ahead_distance instead"
            )
        return 0

        bp_lib = self.world.get_blueprint_library()
        walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
        adult_bps = []
        child_bps = []
        for blueprint in walker_bps:
            age = ""
            if blueprint.has_attribute("age"):
                age = str(blueprint.get_attribute("age")).lower()
            (child_bps if "child" in age else adult_bps).append(blueprint)

        ego_transform = self._ego_vehicle.get_transform()
        forward = ego_transform.get_forward_vector()
        carla_map = self.world.get_map()

        spawned = 0
        spawn_targets: list[tuple[carla.Actor, carla.Waypoint]] = []
        for i in range(count):
            distance = random.uniform(min_distance, max_distance)
            target = ego_transform.location + carla.Location(
                x=forward.x * distance,
                y=forward.y * distance,
                z=0.0,
            )
            road_wp = carla_map.get_waypoint(target, project_to_road=True)
            if road_wp is None:
                continue
            right = road_wp.transform.get_right_vector()
            side = 1.0 if random.random() < 0.5 else -1.0
            offset = side * (road_wp.lane_width / 2.0 + 1.0)
            sidewalk_location = road_wp.transform.location + carla.Location(
                x=right.x * offset, y=right.y * offset, z=0.0
            )
            waypoint = carla_map.get_waypoint(
                sidewalk_location, project_to_road=True,
                lane_type=carla.LaneType.Sidewalk,
            )
            if waypoint is None:
                continue
            location = waypoint.transform.location
            location.z += 0.2

            use_child = child_bps and random.random() < child_ratio
            blueprint = random.choice(child_bps if use_child else adult_bps or walker_bps)
            if blueprint.has_attribute("is_invincible"):
                blueprint.set_attribute("is_invincible", "false")

            walker = self.world.try_spawn_actor(
                blueprint, carla.Transform(location, waypoint.transform.rotation)
            )
            if walker is None:
                continue
            self._npc_walkers.append(walker)
            spawn_targets.append((walker, waypoint))
            spawned += 1

        if not spawn_targets:
            return 0

        controller_bp = bp_lib.find("controller.ai.walker")
        controllers: list[tuple[carla.Actor, carla.Waypoint]] = []
        for walker, waypoint in spawn_targets:
            controller = self.world.try_spawn_actor(
                controller_bp, carla.Transform(), attach_to=walker
            )
            if controller is not None:
                controllers.append((controller, waypoint))

        # Controllers need one tick to materialise before they can start.
        self.world.tick()

        for controller, waypoint in controllers:
            sidewalk_forward = waypoint.transform.get_forward_vector()
            target = waypoint.transform.location + carla.Location(
                x=sidewalk_forward.x * 20.0,
                y=sidewalk_forward.y * 20.0,
                z=0.0,
            )
            controller.start()
            controller.go_to_location(target)
            controller.set_max_speed(1.2 + random.random() * 0.6)
            self._walker_controllers.append(controller)

        logger.info("Pedestrians ahead spawned: %d/%d (with controllers)", spawned, count)
        return spawned

    @staticmethod
    def _is_offroad(carla_map: carla.Map, location: carla.Location) -> bool:
        """True when `location` is on a sidewalk/shoulder and not in a lane.

        `project_to_road=False` returns None when the point does not fall on
        a lane of the requested type, which is exactly the test we need.
        """
        driving = carla_map.get_waypoint(
            location, project_to_road=False, lane_type=carla.LaneType.Driving
        )
        if driving is not None:
            return False

        walkable = carla_map.get_waypoint(
            location,
            project_to_road=False,
            lane_type=carla.LaneType.Sidewalk
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking,
        )
        if walkable is None:
            return False

        nearest = carla_map.get_waypoint(location, project_to_road=True)
        if nearest is not None and nearest.is_junction:
            return False
        return True

    def spawn_pedestrians_sidewalk(self, count: int, min_distance: float = 12.0,
                                   max_distance: float = 45.0,
                                   child_ratio: float = 0.3) -> int:
        """Places standing pedestrians on the sidewalk ahead of the ego.

        They do not move. Each candidate location is checked against the lane
        geometry (`_is_offroad`) so a walker cannot land in a driving lane; the
        straight forward ray diverges from the road on curves and junctions,
        which is how in-lane placements happened before that check existed.
        Moving pedestrians come from `spawn_npc_walkers`. No controllers are
        attached: spawning controllers here crashed the Python client with
        SIGSEGV on several maps.
        """
        if count <= 0 or self._ego_vehicle is None:
            return 0

        bp_lib = self.world.get_blueprint_library()
        walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
        adult_bps = []
        child_bps = []
        for blueprint in walker_bps:
            age = ""
            if blueprint.has_attribute("age"):
                age = str(blueprint.get_attribute("age")).lower()
            (child_bps if "child" in age else adult_bps).append(blueprint)

        ego_transform = self._ego_vehicle.get_transform()
        forward = ego_transform.get_forward_vector()
        carla_map = self.world.get_map()

        ego_right = ego_transform.get_right_vector()
        ego_wp = carla_map.get_waypoint(ego_transform.location, project_to_road=True)
        ego_lane_width = ego_wp.lane_width if ego_wp is not None else 3.5

        spawned = 0
        attempts = 0
        # The retry budget also covers lane rejections: most rejected candidates
        # are dropped by the lane-type check below, not by a spawn collision.
        max_attempts = max(count * 10, count)
        while spawned < count and attempts < max_attempts:
            attempts += 1
            distance = random.uniform(min_distance, max_distance)
            base = ego_transform.location + carla.Location(
                x=forward.x * distance, y=forward.y * distance, z=0.0
            )

            use_child = child_bps and random.random() < child_ratio
            blueprint = random.choice(
                child_bps if use_child else adult_bps or walker_bps
            )
            if blueprint.has_attribute("is_invincible"):
                blueprint.set_attribute("is_invincible", "false")

            # Place relative to the ego lane, not to the target lane: the ego
            # may be in an adjacent lane, and a target-relative offset can land
            # inside its path. Try both sides and several distances.
            walker = None
            for side in (1.0, -1.0):
                for extra in (3.0, 4.0, 5.0, 6.0):
                    lateral = side * (ego_lane_width / 2.0 + extra)
                    location = base + carla.Location(
                        x=ego_right.x * lateral,
                        y=ego_right.y * lateral,
                        z=0.0,
                    )
                    location.z += 0.2
                    # The forward ray diverges from the road on curves and at
                    # junctions, so a lateral offset alone does not keep the
                    # walker out of a lane. Require the destination to resolve
                    # to a non-driving lane, and reject junction geometry.
                    if not self._is_offroad(carla_map, location):
                        continue
                    walker = self.world.try_spawn_actor(
                        blueprint,
                        carla.Transform(
                            location,
                            carla.Rotation(yaw=ego_transform.rotation.yaw),
                        ),
                    )
                    if walker is not None:
                        break
                if walker is not None:
                    break
            if walker is None:
                continue
            self._npc_walkers.append(walker)
            spawned += 1

        logger.info("Sidewalk pedestrians spawned: %d/%d (%d attempts)",
                    spawned, count, attempts)
        return spawned

    # ── NPC Walkers ──────────────────────────────────────────────────────────

    def spawn_npc_walkers(self, count: int, child_ratio: float = 0.3,
                          near_radius: float = 90.0,
                          ahead_distance: float = 0.0) -> int:
        """Spawns NPC pedestrians with AI movement controllers.

        Pedestrians are biased towards children (`child_ratio`) and towards a
        point `ahead_distance` metres in front of the ego, so they appear in
        the camera instead of spreading over the whole map. A radius of 90 m
        around the ego was too wide: most walkers stayed on distant sidewalks.
        """
        bp_lib = self.world.get_blueprint_library()
        walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
        walker_controller_bp = bp_lib.find("controller.ai.walker")

        adult_bps = []
        child_bps = []
        for blueprint in walker_bps:
            age = ""
            if blueprint.has_attribute("age"):
                age = str(blueprint.get_attribute("age")).lower()
            (child_bps if "child" in age else adult_bps).append(blueprint)

        ego_location = self._ego_vehicle.get_location() if self._ego_vehicle else None
        center = ego_location
        if ego_location is not None and ahead_distance > 0.0:
            forward = self._ego_vehicle.get_transform().get_forward_vector()
            center = ego_location + carla.Location(
                x=forward.x * ahead_distance,
                y=forward.y * ahead_distance,
                z=0.0,
            )

        # Get random points on the navigation mesh (sidewalks), preferring ones
        # close to the point ahead of the ego so pedestrians show up in frame.
        spawn_points = []
        attempts = 0
        while len(spawn_points) < count and attempts < count * 12:
            attempts += 1
            location = self.world.get_random_location_from_navigation()
            if location is None:
                continue
            if center is not None and location.distance(center) > near_radius:
                continue
            spawn_points.append(carla.Transform(location))

        if not spawn_points:
            logger.warning("Failed to find pedestrian spawn points")
            return 0

        # Spawn pedestrians, mixing adults and children
        batch = []
        for spawn_point in spawn_points:
            use_child = child_bps and random.random() < child_ratio
            blueprint = random.choice(child_bps if use_child else adult_bps or walker_bps)
            if blueprint.has_attribute("is_invincible"):
                blueprint.set_attribute("is_invincible", "false")
            batch.append(carla.command.SpawnActor(blueprint, spawn_point))

        walker_responses = self.client.apply_batch_sync(batch, True)
        walkers_ids = [r.actor_id for r in walker_responses if not r.error]

        # Spawn controllers
        batch = []
        for wid in walkers_ids:
            batch.append(
                carla.command.SpawnActor(
                    walker_controller_bp,
                    carla.Transform(),
                    wid,
                )
            )
        ctrl_responses = self.client.apply_batch_sync(batch, True)
        ctrl_ids = [r.actor_id for r in ctrl_responses if not r.error]

        # One tick to materialize actors in the world
        self.world.tick()

        # Start controllers
        for ctrl_id in ctrl_ids:
            ctrl = self.world.get_actor(ctrl_id)
            if ctrl:
                ctrl.start()
                ctrl.go_to_location(self.world.get_random_location_from_navigation())
                ctrl.set_max_speed(1.0 + random.random())
                self._walker_controllers.append(ctrl)

        self._npc_walkers = [self.world.get_actor(wid) for wid in walkers_ids if self.world.get_actor(wid)]

        spawned = len(self._npc_walkers)
        logger.info("NPC pedestrians spawned: %d/%d", spawned, count)
        return spawned

    def retarget_idle_walkers(self, speed_threshold: float = 0.1) -> int:
        """Sends a new destination to walkers that have stopped moving.

        `go_to_location` is a one-shot command: a walker that reaches its
        destination stands there for the rest of the episode. Calling this
        periodically keeps the pedestrian population in motion.
        """
        retargeted = 0
        for controller in self._walker_controllers:
            parent = getattr(controller, "parent", None)
            if parent is None or not parent.is_alive:
                continue
            velocity = parent.get_velocity()
            speed = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
            if speed > speed_threshold:
                continue
            destination = self.world.get_random_location_from_navigation()
            if destination is None:
                continue
            try:
                controller.go_to_location(destination)
                retargeted += 1
            except RuntimeError:
                continue
        return retargeted

    # ── Ego vehicle ──────────────────────────────────────────────────────────

    def spawn_ego_vehicle(self, blueprint_filter: str = "vehicle.tesla.model3") -> carla.Actor:
        """Spawns the ego-vehicle with Autopilot enabled."""
        bp_lib = self.world.get_blueprint_library()
        bps = bp_lib.filter(blueprint_filter)
        if not bps:
            bps = bp_lib.filter("vehicle.*")

        bp = random.choice(bps)
        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        ego = None
        for sp in spawn_points:
            ego = self.world.try_spawn_actor(bp, sp)
            if ego:
                break

        if ego is None:
            raise RuntimeError("Failed to spawn ego-vehicle")

        ego.set_autopilot(True, self.tm_port)
        self._ego_vehicle = ego
        logger.info("Ego vehicle: %s (id=%d)", ego.type_id, ego.id)
        return ego

    @property
    def ego_vehicle(self) -> Optional[carla.Actor]:
        return self._ego_vehicle

    @property
    def friction(self) -> float:
        """Tire friction currently applied for the selected weather preset."""
        return self._friction

    # ── Simulation Tick ──────────────────────────────────────────────────────

    def tick(self) -> int:
        """Executes one step of the synchronous simulation. Returns frame_id."""
        return self.world.tick()

    # ── Cleanup ──────────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        """Destroys all spawned actors and disables synchronous mode."""
        logger.info("Cleaning up actors...")

        # Stop pedestrian controllers
        for ctrl in self._walker_controllers:
            try:
                ctrl.stop()
            except Exception:
                pass

        all_actors = []
        if self._ego_vehicle:
            all_actors.append(self._ego_vehicle)
        all_actors.extend(self._npc_vehicles)
        all_actors.extend(self._npc_walkers)
        all_actors.extend(self._npc_cyclists)
        all_actors.extend(self._npc_motorcycles)
        all_actors.extend(self._walker_controllers)

        actor_ids = [a.id for a in all_actors if a and a.is_alive]
        if actor_ids:
            self.client.apply_batch_sync(
                [carla.command.DestroyActor(aid) for aid in actor_ids], True
            )

        self._ego_vehicle = None
        self._npc_vehicles.clear()
        self._npc_walkers.clear()
        self._npc_cyclists.clear()
        self._npc_motorcycles.clear()
        self._walker_controllers.clear()
        self.npc_profile_records.clear()

        # Disable synchronous mode
        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)

        logger.info("Cleanup completed")
