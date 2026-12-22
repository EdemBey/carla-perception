"""Behavioural profiles for NPC traffic.

CARLA's Traffic Manager drives every NPC with the same rule set. Real traffic is
not homogeneous: some drivers keep a long gap and drive below the limit, others
tailgate and run amber lights. This module gives NPCs one of three profiles so a
scenario can be run in "cautious", "normal", "aggressive" or a mixed traffic
stream.

The numbers are **behavioural placeholders**, not a calibrated model of human
drivers. They are chosen to span the range reported for the Intelligent Driver
Model (IDM): a desired time gap of roughly 1.0-2.0 s, comfortable deceleration
around 2 m/s^2, and a share of drivers who disregard signals. Calibrating them
against a naturalistic-driving dataset (NGSIM, highD) is future work; the point
of the profiles is that the mix is explicit and reproducible, so results can be
compared across runs and against the literature.

The Traffic Manager percentage arguments are "percent slower than the speed
limit", so a positive value means slower driving.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """Traffic Manager parameters for one driver type."""

    name: str
    speed_difference_pct: float
    leading_distance_m: float
    ignore_lights_pct: float
    ignore_signs_pct: float
    auto_lane_change: bool

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "speed_difference_pct": self.speed_difference_pct,
            "leading_distance_m": self.leading_distance_m,
            "ignore_lights_pct": self.ignore_lights_pct,
            "ignore_signs_pct": self.ignore_signs_pct,
            "auto_lane_change": self.auto_lane_change,
        }


# Time-gap anchor: IDM desired time gap T is usually 1.0-2.0 s. At 10 m/s that
# is 10-20 m, which is the range the leading distances below aim at once the
# Traffic Manager adds its speed-dependent term.
NPC_PROFILES: dict[str, Profile] = {
    "cautious": Profile(
        name="cautious",
        speed_difference_pct=30.0,
        leading_distance_m=4.0,
        ignore_lights_pct=0.0,
        ignore_signs_pct=0.0,
        auto_lane_change=False,
    ),
    "normal": Profile(
        name="normal",
        speed_difference_pct=0.0,
        leading_distance_m=2.0,
        ignore_lights_pct=0.0,
        ignore_signs_pct=0.0,
        auto_lane_change=True,
    ),
    "aggressive": Profile(
        name="aggressive",
        speed_difference_pct=-10.0,
        leading_distance_m=1.0,
        ignore_lights_pct=15.0,
        ignore_signs_pct=10.0,
        auto_lane_change=True,
    ),
}

# Weights for each named mix. "none" means no traffic at all.
PROFILE_MIXES: dict[str, tuple[tuple[str, float], ...]] = {
    "none": (),
    "cautious": (("cautious", 1.0),),
    "normal": (("normal", 1.0),),
    "aggressive": (("aggressive", 1.0),),
    "mixed": (("cautious", 0.3), ("normal", 0.5), ("aggressive", 0.2)),
}


def choose_profile(mix: str, rng: random.Random) -> Profile:
    """Draws one profile from a named mix."""
    if mix not in PROFILE_MIXES:
        raise ValueError(
            f"unknown traffic profile mix: {mix!r}. "
            f"Available: {sorted(PROFILE_MIXES)}"
        )
    weights = PROFILE_MIXES[mix]
    if not weights:
        raise ValueError("the 'none' mix has no profiles")
    names = [name for name, _ in weights]
    values = [weight for _, weight in weights]
    name = rng.choices(names, weights=values, k=1)[0]
    return NPC_PROFILES[name]


def apply_profile(traffic_manager, actor, profile: Profile) -> None:
    """Applies a profile to one actor through the Traffic Manager."""
    traffic_manager.vehicle_percentage_speed_difference(actor, profile.speed_difference_pct)
    traffic_manager.distance_to_leading_vehicle(actor, profile.leading_distance_m)
    traffic_manager.ignore_lights_percentage(actor, profile.ignore_lights_pct)
    traffic_manager.ignore_signs_percentage(actor, profile.ignore_signs_pct)
    traffic_manager.auto_lane_change(actor, profile.auto_lane_change)


def spawn_traffic(world, client, traffic_manager, count: int, mix: str,
                  tm_port: int, seed: int = 42, min_distance_from=None,
                  min_distance_m: float = 12.0) -> list[dict]:
    """Spawns `count` NPC vehicles and assigns each one a profile.

    Returns one record per spawned vehicle, so a run can be audited afterwards.
    Vehicles closer than `min_distance_m` to `min_distance_from` are skipped so
    the ego does not start inside another car.
    """
    if count <= 0 or mix == "none":
        return []

    rng = random.Random(seed)
    library = world.get_blueprint_library()
    blueprints = [
        bp for bp in library.filter("vehicle.*")
        if bp.has_attribute("number_of_wheels")
        and int(bp.get_attribute("number_of_wheels")) == 4
    ]
    if not blueprints:
        raise RuntimeError("no four-wheeled vehicle blueprints available")
    spawn_points = list(world.get_map().get_spawn_points())
    rng.shuffle(spawn_points)

    records: list[dict] = []
    for spawn_point in spawn_points:
        if len(records) >= count:
            break
        if min_distance_from is not None:
            if spawn_point.location.distance(min_distance_from) < min_distance_m:
                continue
        blueprint = rng.choice(blueprints)
        actor = world.try_spawn_actor(blueprint, spawn_point)
        if actor is None:
            continue
        profile = choose_profile(mix, rng)
        actor.set_autopilot(True, tm_port)
        apply_profile(traffic_manager, actor, profile)
        records.append({"actor_id": actor.id, "profile": profile.as_dict()})

    return records
