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
import random
import time
from typing import Optional

import carla

logger = logging.getLogger(__name__)


# Mapping of string presets to carla.WeatherParameters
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
}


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
        self._walker_controllers: list[carla.Actor] = []
        self._ego_vehicle: Optional[carla.Actor] = None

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

    # ── Maps ─────────────────────────────────────────────────────────────────

    def load_map(self, map_name: str) -> None:
        """Loads a specific map."""
        logger.info("Loading map: %s", map_name)
        self.world = self.client.load_world(map_name)

        # Synchronous mode is required for stable data capture
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 20 FPS simulation
        self.world.apply_settings(settings)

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
        logger.debug("Weather set to: %s", weather_name)

    def set_random_weather(self, weather_list: list[str]) -> str:
        """Sets random weather from the provided list."""
        chosen = random.choice(weather_list)
        self.set_weather(chosen)
        return chosen

    # ── NPC Vehicles ─────────────────────────────────────────────────────────

    def spawn_npc_vehicles(self, count: int) -> int:
        """Spawns NPC vehicles with Autopilot enabled. Returns the actual number spawned."""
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

    # ── NPC Walkers ──────────────────────────────────────────────────────────

    def spawn_npc_walkers(self, count: int) -> int:
        """Spawns NPC pedestrians with AI movement controllers."""
        bp_lib = self.world.get_blueprint_library()
        walker_bps = bp_lib.filter("walker.pedestrian.*")
        walker_controller_bp = bp_lib.find("controller.ai.walker")

        # Get random points on navigation mesh (sidewalks)
        spawn_points = []
        for _ in range(count):
            loc = self.world.get_random_location_from_navigation()
            if loc:
                spawn_points.append(carla.Transform(loc))

        if not spawn_points:
            logger.warning("Failed to find pedestrian spawn points")
            return 0

        # Spawn pedestrians
        batch = []
        for sp in spawn_points:
            bp = random.choice(walker_bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            batch.append(carla.command.SpawnActor(bp, sp))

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
        all_actors.extend(self._walker_controllers)

        actor_ids = [a.id for a in all_actors if a and a.is_alive]
        if actor_ids:
            self.client.apply_batch_sync(
                [carla.command.DestroyActor(aid) for aid in actor_ids], True
            )

        self._ego_vehicle = None
        self._npc_vehicles.clear()
        self._npc_walkers.clear()
        self._walker_controllers.clear()

        # Disable synchronous mode
        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)

        logger.info("Cleanup completed")
