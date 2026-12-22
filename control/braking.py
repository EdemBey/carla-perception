"""Braking policy shared by the simulator and the robot.

The controller takes detections and the current speed, and returns a command.
It knows nothing about CARLA or about motors: the caller applies the command
either to `VehicleControl` or to the motor driver.

Two policies live here, selected by ``BrakingConfig.policy``:

``ttc`` (default, historical)
    Time-to-collision thresholds plus a stopping-distance check. Kept
    unchanged for the frozen 108-run closed-loop table.

``envelope``
    One law for both obstacles and visibility. The car may only drive as fast
    as it can stop inside the room it can see to be clear::

        v_safe(D) = -a*r + sqrt((a*r)**2 + 2*a*D)

    with ``D`` the free distance to the object (or to the edge of the
    visibility range) minus a standoff, ``r`` the reaction time and ``a`` the
    deceleration. The same function is used with ``comfort_decel_mps2`` for
    the approach curve and ``design_decel_mps2`` for the emergency threshold,
    so there is no separate "caution" band to get stuck in.

Safety rules that hold in both policies:

* **Watchdog**: if no fresh frame arrives within `watchdog_ms`, brake fully.
  A silent camera is more dangerous than a false detection.
* **Emergency stop**: an external flag (physical button) overrides everything.
* **Latched emergency**: do not release the brake because the gap is closing.
* **Corridor filter**: an object is a threat only if its lateral offset is
  inside the ego corridor; a pedestrian on the pavement must not stop the car.
  With ``corridor_prediction`` the offset predicted for the moment the ego
  arrives counts too, and such a threat gets the comfort brake, not the
  emergency one.

The emergency stop must *also* cut motor power in hardware. Software alone is
not a safety mechanism.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from perception.distance import MonocularDistance
from perception.types import Box

STATE_NORMAL = "normal"
STATE_CAUTION = "caution"
STATE_EMERGENCY = "emergency"
STATE_STOPPED = "stopped"
STATE_HOLD = "hold"

# Below this the car counts as standing, for the reported state and for the
# closed-loop summary alike. The hold brake itself still engages at 0.5 m/s.
STANDSTILL_SPEED_MPS = 0.1

# Deceleration the measured brake curve delivers per unit of command, fitted
# to the 10 m/s calibration row (0.1 -> 2.56, 1.0 -> 8.35 m/s^2) because it is
# the most conservative row. The 5 m/s row is not used: it exceeds the friction
# limit and is a measurement artefact (steps shorter than the actuation lag).
BRAKE_CURVE_INTERCEPT = 2.0
BRAKE_CURVE_SLOPE = 6.3

# A pedestrian walks at about 1.4 m/s; anything faster than this from frame
# differences is a track switch or ranging noise.
MAX_LATERAL_SPEED_MPS = 3.0

# Frames in the bearing track, and the least evidence for a prediction.
LATERAL_TRACK_FRAMES = 10
BEARING_MIN_SAMPLES = 6
BEARING_MIN_SPAN_S = 0.25
# One-sided 97.7 % Student-t quantile by degrees of freedom (n - 2): the
# "2 sigma" bound, widened because sigma is estimated from 4-8 residuals. With
# a flat 2.0, a standing pedestrian braked the car in 1 of 200 noisy runs.
BEARING_T_QUANTILE = {4: 2.87, 5: 2.57, 6: 2.40, 7: 2.30, 8: 2.23}


def bearing_prediction(track: list[tuple[float, float, float]],
                       speed_mps: float) -> tuple[float, float, float] | None:
    """``(y_pred, sigma_y, D)`` at the moment the ego reaches the object.

    ``track`` holds ``(now_ms, beta, longitudinal_m)`` with ``beta`` the
    bearing ``lateral / longitudinal``. Only the bearing rate is fitted: the
    range rate is the ego speed, so differentiating the monocular range (whose
    error read as inward motion) is avoided. For an object at constant ``y``,
    ``beta' = y * v / D**2``, hence ``y_pred = D**2 * beta' / v``.
    """
    n = len(track)
    if n < BEARING_MIN_SAMPLES or n <= 2:
        return None
    times = [(sample[0] - track[0][0]) / 1000.0 for sample in track]
    if times[-1] < BEARING_MIN_SPAN_S - 1e-9:
        return None
    betas = [sample[1] for sample in track]
    t_mean = sum(times) / n
    b_mean = sum(betas) / n
    sxx = sum((t - t_mean) ** 2 for t in times)
    if sxx <= 0.0:
        return None
    slope = sum((t - t_mean) * (b - b_mean) for t, b in zip(times, betas)) / sxx
    sse = sum((b - b_mean - slope * (t - t_mean)) ** 2 for t, b in zip(times, betas))
    sigma_slope = math.sqrt(sse / (n - 2) / sxx)
    ranges = sorted(sample[2] for sample in track[-3:])
    v = max(speed_mps, 0.1)
    # The slope belongs to the mean sample time, not the latest: refer the
    # range there too, or a standing object read as walking in at short range.
    distance = ranges[len(ranges) // 2]
    at_mean = distance + v * (times[-1] - t_mean)
    return (at_mean * at_mean * slope / v,
            at_mean * at_mean * sigma_slope / v, distance)


def predicted_in_corridor(longitudinal_m: float, lateral_m: float,
                          v_lat_mps: float, speed_mps: float,
                          half_width_m: float, min_inward_mps: float = 0.0,
                          entry_window_s: float = math.inf) -> bool:
    """Whether the object is inside the corridor when the ego reaches it.

    An object outside the corridor only counts if it moves toward the axis at
    ``min_inward_mps`` or more and reaches the corridor edge within
    ``entry_window_s``.
    """
    if abs(lateral_m) < half_width_m:
        return True
    if v_lat_mps * lateral_m >= 0.0 or abs(v_lat_mps) < min_inward_mps:
        return False
    if (abs(lateral_m) - half_width_m) / abs(v_lat_mps) > entry_window_s:
        return False
    t_reach = longitudinal_m / max(speed_mps, 0.1)
    return abs(lateral_m + v_lat_mps * t_reach) < half_width_m


def speed_envelope(room_m: float, decel_mps2: float,
                   reaction_time_s: float) -> float:
    """Fastest speed that still stops within ``room_m`` metres of braking room."""
    if room_m <= 0.0:
        return 0.0
    reaction = decel_mps2 * reaction_time_s
    return -reaction + math.sqrt(reaction * reaction + 2.0 * decel_mps2 * room_m)


def command_for_decel(decel_mps2: float) -> float:
    """Inverse of the measured brake curve: deceleration -> brake command."""
    return max(0.0, min(1.0, (decel_mps2 - BRAKE_CURVE_INTERCEPT) / BRAKE_CURVE_SLOPE))


@dataclass
class Command:
    """What the vehicle should do this cycle."""

    throttle: float = 0.0
    brake: float = 0.0
    steer: float = 0.0
    state: str = STATE_NORMAL
    reason: str = ""
    distance_m: float | None = None
    ttc_s: float | None = None
    target_speed_mps: float | None = None

    @property
    def is_emergency(self) -> bool:
        return self.state in (STATE_EMERGENCY, STATE_STOPPED)


@dataclass
class BrakingConfig:
    max_speed_mps: float = 5.0
    min_confidence: float = 0.45
    caution_ttc_s: float = 2.5
    emergency_ttc_s: float = 1.5
    nominal_decel_mps2: float = 2.0
    max_decel_mps2: float = 8.0
    reaction_time_s: float = 0.21
    watchdog_ms: float = 200.0
    cruise_throttle: float = 0.4

    # -- envelope policy ------------------------------------------------
    policy: str = "ttc"              # "ttc", "envelope" or "proportional"
    standoff_m: float = 4.0          # stop this far behind the object, bumper to object
    camera_to_bumper_m: float = 0.9  # camera sits 0.9 m behind the front bumper
    comfort_decel_mps2: float = 2.0  # planning deceleration
    design_decel_mps2: float = 6.0   # emergency deceleration, derated from the brake curve
    hold_gap_m: float = 5.0          # bumper gap at which a stopped car keeps holding
    hold_release_s: float = 1.0      # obstacle must be gone this long before releasing
    obstacle_memory_s: float = 0.4   # a missed frame must not look like a clear road
    # A latched car whose obstacle was last seen nearer than this, or with its
    # feet below the frame, never releases on a lost detection: at 0.1 m the
    # pedestrian drops out of the image and "nothing seen" meant "drive into it".
    min_release_gap_m: float = 1.5
    # Lateral half-width of the driving corridor. The ego is 2.16 m wide and a
    # pedestrian about 0.6 m, so a centre at 1.38 m is still inside the swept
    # path. At 1.2 m the hold was released while the walker was still beside the
    # bumper, and at 3 m/s the car crept to about 0.3 m.
    corridor_half_width_m: float = 1.4
    # Proportional policy: how fast the brake command may rise, per second.
    # 4.0/s means 0.2 per 50 ms tick, so a full brake takes a quarter second
    # instead of one frame.
    brake_rate_per_s: float = 4.0
    # Envelope/proportional only: also treat an object outside the corridor as
    # a threat when its lateral motion, measured from successive detections,
    # puts it inside the corridor by the time the ego arrives. Off by default
    # so the frozen tables stay reproducible.
    corridor_prediction: bool = False
    # Predicted threats only: box jitter on a standing pedestrian must not
    # count as walking in; a walker moves at about 1.4 m/s.
    corridor_min_inward_mps: float = 0.5
    # Predicted threats only: a walker who reaches the corridor edge later than
    # this does not brake the car now.
    corridor_entry_window_s: float = 3.0


class BrakingController:
    """Deterministic braking policy with a watchdog."""

    def __init__(self, distance: MonocularDistance, config: BrakingConfig | None = None) -> None:
        self.distance = distance
        self.config = config or BrakingConfig()
        self._last_frame_ms: float | None = None
        self._last_command = Command()
        self._latched_emergency = False
        self._last_seen_ms: float | None = None
        self._last_distance_m: float | None = None
        self._last_point_blank = False
        self._hold_until_ms: float | None = None
        self._last_update_ms: float | None = None
        self._last_dt: float = 0.05
        # (now_ms, bearing, longitudinal_m) of the nearest off-corridor
        # detection, last LATERAL_TRACK_FRAMES.
        self._lateral_track: list[tuple[float, float, float]] = []
        self._predicted_threat = False
        self._ranges: dict[Box, tuple[float, float]] = {}

    # ── Main entry point ─────────────────────────────────────────────────────

    def update(
        self,
        detections: Iterable[Box],
        speed_mps: float,
        now_ms: float,
        frame_time_ms: float | None = None,
        emergency_stop: bool = False,
        visibility_m: float | None = None,
        ranges: dict[Box, tuple[float, float]] | None = None,
    ) -> Command:
        """``ranges`` maps a detection to a ``(range_m, lateral_m)`` that replaces
        the monocular estimate (truth/stereo experiments; envelope and
        proportional only). Boxes not in it keep the monocular estimate."""
        config = self.config
        self._ranges = ranges or {}

        # 1. Physical emergency stop wins over everything.
        if emergency_stop:
            return self._remember(Command(
                brake=1.0, state=STATE_STOPPED, reason="emergency stop engaged"
            ))

        previous_ms = self._last_update_ms
        self._last_update_ms = now_ms
        self._last_dt = (0.05 if previous_ms is None
                         else max(0.01, min(0.2, (now_ms - previous_ms) / 1000.0)))

        # 2. Watchdog: it tracks the *frame* time, not the call time. A loop
        # that keeps running while the camera is silent must still brake.
        if frame_time_ms is None:
            frame_time_ms = now_ms
        if self._last_frame_ms is None or frame_time_ms != self._last_frame_ms:
            self._last_frame_ms = frame_time_ms

        gap = now_ms - self._last_frame_ms
        if gap > config.watchdog_ms:
            return self._remember(Command(
                brake=1.0, state=STATE_EMERGENCY,
                reason=f"watchdog: no frame for {gap:.0f} ms",
            ))

        if config.policy == "envelope":
            return self._update_envelope(detections, speed_mps, now_ms, visibility_m)
        if config.policy == "proportional":
            return self._update_proportional(detections, speed_mps, now_ms, visibility_m)
        return self._update_ttc(detections, speed_mps, now_ms)

    # ── Historical TTC policy ────────────────────────────────────────────────

    def _update_proportional(self, detections: Iterable[Box], speed_mps: float,
                             now_ms: float,
                             visibility_m: float | None) -> Command:
        """Continuous brake from the speed and the room left.

        ``a = v^2 / (2 * room)`` is the deceleration that stops the car exactly
        at the standoff after the reaction distance. It is converted through the
        measured brake curve, capped at the physical maximum, and the command is
        rate-limited so the car does not snap to full brake on the last metres.
        Full brake is still latched, but only when the required deceleration is
        above what the tyres can deliver.
        """
        config = self.config
        camera_to_bumper = config.camera_to_bumper_m

        distance = self._corridor_distance(detections, speed_mps, now_ms)
        held_distance = self._held_obstacle_distance(now_ms)

        if (distance is None and speed_mps <= 0.5 and self._hold_active(now_ms)
                and held_distance is not None
                and held_distance - camera_to_bumper <= config.hold_gap_m):
            self._latched_emergency = True
            return self._remember(Command(
                brake=1.0, state=self._hold_label(speed_mps),
                reason="hold: object last seen, no fresh detection",
                distance_m=held_distance, target_speed_mps=0.0,
            ))
        if distance is None and speed_mps <= 0.5:
            self._release_latch(now_ms, speed_mps)
            if self._latched_emergency and self._last_point_blank:
                return self._point_blank_hold(speed_mps)

        room = None if distance is None else (
            distance - camera_to_bumper - config.standoff_m)
        vis_room = None
        if visibility_m is not None:
            vis_room = visibility_m - camera_to_bumper - config.standoff_m

        rooms = [value for value in (room, vis_room) if value is not None]
        if not rooms:
            if (speed_mps <= 0.5 and self._hold_active(now_ms)
                    and held_distance is not None
                    and held_distance - camera_to_bumper <= config.hold_gap_m):
                self._latched_emergency = True
                return self._remember(Command(
                    brake=1.0, state=self._hold_label(speed_mps),
                    reason="hold: object last seen, no fresh detection",
                    distance_m=held_distance, target_speed_mps=0.0,
                ))
            self._release_latch(now_ms, speed_mps)
            if self._latched_emergency:
                # A latched emergency brake has to survive the object
                # vanishing. Releasing it here let the car return to throttle
                # and drive into a pedestrian it had already decided to stop
                # for: with a 1.5 s detector blackout at 50 km/h the car went
                # back to throttle after the impact and passed the pedestrian
                # at full speed instead of coming to rest. The ttc
                # policy already checked the latch before its clear-road
                # branch; the envelope and proportional paths did not.
                return self._remember(Command(
                    brake=1.0, state=self._hold_label(speed_mps),
                    reason="emergency braking latched, object lost",
                    distance_m=held_distance, target_speed_mps=0.0,
                ))
            return self._remember(Command(
                throttle=config.cruise_throttle, state=STATE_NORMAL,
                reason="clear road",
                target_speed_mps=config.max_speed_mps,
            ))

        effective_room = min(rooms)
        bumper_gap = None if distance is None else distance - camera_to_bumper
        ttc = None
        if distance is not None and speed_mps > 0.1:
            ttc = self.distance.time_to_collision(distance, speed_mps)

        if (bumper_gap is not None and bumper_gap <= config.hold_gap_m
                and speed_mps <= 0.5):
            self._latched_emergency = True
            self._extend_hold(now_ms)
            return self._remember(Command(
                brake=1.0, state=self._hold_label(speed_mps),
                reason=f"hold: object {bumper_gap:.1f} m ahead",
                distance_m=distance, ttc_s=ttc, target_speed_mps=0.0,
            ))

        if self._latched_emergency and speed_mps > 0.5:
            return self._remember(Command(
                brake=1.0, state=STATE_EMERGENCY,
                reason="emergency braking latched",
                distance_m=distance, ttc_s=ttc, target_speed_mps=0.0,
            ))
        self._clear_far_latch(speed_mps, bumper_gap)

        # Room that is actually available for braking, after the reaction.
        brake_room = max(0.0, effective_room - speed_mps * config.reaction_time_s)
        required = speed_mps ** 2 / (2.0 * max(brake_room, 0.1))
        predicted = self._predicted_only(room, vis_room)

        if required > config.max_decel_mps2 and not predicted:
            self._latched_emergency = True
            return self._remember(Command(
                brake=1.0, state=STATE_EMERGENCY,
                reason=(f"over physical limit: {required:.1f} > "
                        f"{config.max_decel_mps2:.1f} m/s2"),
                distance_m=distance, ttc_s=ttc, target_speed_mps=0.0,
            ))

        target_brake = (command_for_decel(required)
                        if required > config.comfort_decel_mps2 else 0.0)
        previous = self._last_command.brake
        max_step = config.brake_rate_per_s * self._last_dt
        if target_brake > previous:
            brake = min(target_brake, previous + max_step)
        else:
            brake = max(target_brake, previous - max_step)

        if brake <= 0.02:
            v_comfort = speed_envelope(max(effective_room, 0.0),
                                       config.comfort_decel_mps2,
                                       config.reaction_time_s)
            return self._remember(Command(
                throttle=config.cruise_throttle, state=STATE_NORMAL,
                reason=f"inside envelope: {speed_mps:.1f} <= {v_comfort:.1f} m/s",
                distance_m=distance, ttc_s=ttc,
                target_speed_mps=min(config.max_speed_mps, v_comfort),
            ))

        return self._remember(Command(
            brake=brake, state=STATE_CAUTION,
            reason=(f"proportional: {required:.1f} m/s2 for "
                    f"{brake_room:.1f} m of room"
                    + (", predicted entry" if predicted else "")),
            distance_m=distance, ttc_s=ttc, target_speed_mps=0.0,
        ))

    def _update_ttc(self, detections: Iterable[Box], speed_mps: float,
                    now_ms: float) -> Command:
        config = self.config

        # 3. Find the most urgent obstacle ahead.
        closest_distance: float | None = None
        closest_ttc: float | None = None

        for box in detections:
            if box.confidence < config.min_confidence:
                continue

            distance = self.distance.estimate(box.class_id, box.height)
            if distance is None or distance <= 0.0:
                continue

            ttc = self.distance.time_to_collision(distance, speed_mps)
            if closest_ttc is None or ttc < closest_ttc:
                closest_ttc = ttc
                closest_distance = distance

        # 3.5 Emergency braking is latched: releasing it as soon as the
        # stopping distance shrinks causes oscillation and a crash.
        if self._latched_emergency and speed_mps > 0.3:
            return self._remember(Command(
                brake=1.0, state=STATE_EMERGENCY,
                reason="emergency braking latched",
                distance_m=closest_distance, ttc_s=closest_ttc,
            ))
        if speed_mps <= 0.3:
            self._latched_emergency = False

        if closest_ttc is None or closest_distance is None:
            return self._remember(Command(
                throttle=config.cruise_throttle, state=STATE_NORMAL, reason="clear road"
            ))

        # 4. How hard would we have to brake to stop before the object?
        available = max(closest_distance - speed_mps * config.reaction_time_s, 0.1)
        required_decel = speed_mps ** 2 / (2.0 * available)

        if required_decel > config.nominal_decel_mps2 or closest_ttc <= config.emergency_ttc_s:
            self._latched_emergency = True
            return self._remember(Command(
                brake=1.0, state=STATE_EMERGENCY,
                reason=f"need {required_decel:.1f} m/s2 over {closest_distance:.1f} m, "
                       f"ttc {closest_ttc:.2f} s",
                distance_m=closest_distance, ttc_s=closest_ttc,
            ))

        # 5. TTC thresholds: caution applies a proportional brake.
        if closest_ttc <= config.caution_ttc_s:
            brake = max(0.15, min(1.0, required_decel / config.max_decel_mps2))
            return self._remember(Command(
                brake=brake, state=STATE_CAUTION,
                reason=f"caution, ttc {closest_ttc:.2f} s, need {required_decel:.1f} m/s2",
                distance_m=closest_distance, ttc_s=closest_ttc,
            ))

        return self._remember(Command(
            throttle=config.cruise_throttle, state=STATE_NORMAL,
            reason=f"clear, ttc {closest_ttc:.2f} s",
            distance_m=closest_distance, ttc_s=closest_ttc,
        ))

    # ── Envelope policy ──────────────────────────────────────────────────────

    def _update_envelope(self, detections: Iterable[Box], speed_mps: float,
                         now_ms: float, visibility_m: float | None) -> Command:
        config = self.config
        camera_to_bumper = config.camera_to_bumper_m

        distance = self._corridor_distance(detections, speed_mps, now_ms)
        # A stopped car holding in front of a pedestrian must not treat one
        # missed frame as a clear road. While the object stays visible the
        # hold clock keeps resetting; only after hold_release_s of consecutive
        # non-detections may the latch be dropped.
        held_distance = self._held_obstacle_distance(now_ms)

        room = None if distance is None else distance - camera_to_bumper - config.standoff_m
        vis_room = None
        if visibility_m is not None:
            vis_room = visibility_m - camera_to_bumper - config.standoff_m

        # A stopped car in front of a pedestrian holds even when the weather
        # supplies a visibility room, because a missed frame is most likely
        # exactly there. Without this branch the hold released to ``normal``
        # under DenseFog on the first missed detection.
        if (distance is None and speed_mps <= 0.5 and self._hold_active(now_ms)
                and held_distance is not None
                and held_distance - camera_to_bumper <= config.hold_gap_m):
            self._latched_emergency = True
            return self._remember(Command(
                brake=1.0, state=self._hold_label(speed_mps),
                reason=(f"hold: object last seen "
                        f"{held_distance - camera_to_bumper:.1f} m ahead, "
                        "no fresh detection"),
                distance_m=held_distance, target_speed_mps=0.0,
            ))
        # Likewise the fog latch: with no detection and the corridor clear for
        # hold_release_s the car may proceed again, limited by the visibility
        # envelope. Without this it stayed latched forever and crawled.
        if distance is None and speed_mps <= 0.5:
            self._release_latch(now_ms, speed_mps)
            if self._latched_emergency and self._last_point_blank:
                return self._point_blank_hold(speed_mps)

        rooms = [value for value in (room, vis_room) if value is not None]
        if not rooms:
            if (speed_mps <= 0.5 and self._hold_active(now_ms)
                    and held_distance is not None
                    and held_distance - camera_to_bumper <= config.hold_gap_m):
                self._latched_emergency = True
                # No _extend_hold here: the hold clock is restarted only by a
                # fresh detection. Restarting it on a dark frame would hold the
                # car forever in front of an obstacle that already left.
                return self._remember(Command(
                    brake=1.0, state=self._hold_label(speed_mps),
                    reason=(f"hold: object last seen "
                            f"{held_distance - camera_to_bumper:.1f} m ahead, "
                            "no fresh detection"),
                    distance_m=held_distance, target_speed_mps=0.0,
                ))
            self._release_latch(now_ms, speed_mps)
            if self._latched_emergency:
                # A latched emergency brake has to survive the object
                # vanishing. Releasing it here let the car return to throttle
                # and drive into a pedestrian it had already decided to stop
                # for: with a 1.5 s detector blackout at 50 km/h the car went
                # back to throttle after the impact and passed the pedestrian
                # at full speed instead of coming to rest. The ttc
                # policy already checked the latch before its clear-road
                # branch; the envelope and proportional paths did not.
                return self._remember(Command(
                    brake=1.0, state=self._hold_label(speed_mps),
                    reason="emergency braking latched, object lost",
                    distance_m=held_distance, target_speed_mps=0.0,
                ))
            return self._remember(Command(
                throttle=config.cruise_throttle, state=STATE_NORMAL,
                reason="clear road",
                target_speed_mps=config.max_speed_mps,
            ))

        effective_room = min(rooms)
        v_comfort = speed_envelope(effective_room, config.comfort_decel_mps2,
                                   config.reaction_time_s)
        v_design = speed_envelope(effective_room, config.design_decel_mps2,
                                  config.reaction_time_s)
        target_speed = min(config.max_speed_mps, v_comfort)
        ttc = None
        if distance is not None and speed_mps > 0.1:
            ttc = self.distance.time_to_collision(distance, speed_mps)

        bumper_gap = None if distance is None else distance - camera_to_bumper

        # 1. Stopped in front of the object: keep holding. Releasing here is
        # what made the old policy crawl into the pedestrian and lurch again.
        if (bumper_gap is not None and bumper_gap <= config.hold_gap_m
                and speed_mps <= 0.5):
            self._latched_emergency = True
            self._extend_hold(now_ms)
            return self._remember(Command(
                brake=1.0, state=self._hold_label(speed_mps),
                reason=f"hold: object {bumper_gap:.1f} m ahead",
                distance_m=distance, ttc_s=ttc, target_speed_mps=0.0,
            ))

        if self._latched_emergency and speed_mps > 0.5:
            return self._remember(Command(
                brake=1.0, state=STATE_EMERGENCY,
                reason="emergency braking latched",
                distance_m=distance, ttc_s=ttc, target_speed_mps=0.0,
            ))
        self._clear_far_latch(speed_mps, bumper_gap)

        # 2. Faster than the design envelope, or out of room: full brake.
        # Not for an object only predicted to enter: it is not in the path yet,
        # so it gets the comfort approach below until the gate sees it inside.
        predicted = self._predicted_only(room, vis_room)
        if (effective_room <= 0.0 or speed_mps > v_design) and not predicted:
            self._latched_emergency = True
            return self._remember(Command(
                brake=1.0, state=STATE_EMERGENCY,
                reason=f"over envelope: {speed_mps:.1f} > {v_design:.1f} m/s "
                       f"with {effective_room:.1f} m room",
                distance_m=distance, ttc_s=ttc, target_speed_mps=0.0,
            ))

        # 3. Above the comfortable curve: brake just enough, and no less.
        if speed_mps > v_comfort + 0.2:
            required = max(0.0, (speed_mps ** 2 - v_comfort ** 2)
                           / (2.0 * max(effective_room, 0.5)))
            brake = max(0.15, command_for_decel(required))
            return self._remember(Command(
                brake=brake, state=STATE_CAUTION,
                reason=f"approach: {speed_mps:.1f} > {v_comfort:.1f} m/s, "
                       f"need {required:.1f} m/s2"
                       + (", predicted entry" if predicted else ""),
                distance_m=distance, ttc_s=ttc, target_speed_mps=target_speed,
            ))

        return self._remember(Command(
            throttle=config.cruise_throttle, state=STATE_NORMAL,
            reason=f"inside envelope: {speed_mps:.1f} <= {v_comfort:.1f} m/s",
            distance_m=distance, ttc_s=ttc, target_speed_mps=target_speed,
        ))

    def _corridor_distance(self, detections: Iterable[Box], speed_mps: float,
                           now_ms: float) -> float | None:
        """Closest in-corridor object, with a short memory for missed frames."""
        config = self.config
        closest: float | None = None
        # nearest off-corridor (distance, lateral, box touches the image border)
        outside: tuple[float, float, bool] | None = None
        for box in detections:
            if box.confidence < config.min_confidence:
                continue
            if box in self._ranges:
                distance, lateral = self._ranges[box]
                truncated = False
            else:
                distance, truncated = self.distance.estimate_detail(box)
            if distance is None or distance <= 0.0:
                continue
            if box not in self._ranges:
                lateral = self.distance.lateral_offset_m(box, distance)
            if lateral is not None and abs(lateral) > config.corridor_half_width_m:
                if outside is None or distance < outside[0]:
                    border = (truncated or box.x1 <= 0.0
                              or box.x2 >= self.distance.width_px - 1)
                    outside = (distance, lateral, border)
                continue
            if truncated:
                # Feet outside the frame: the true range is below the blind-zone
                # boundary, so the object is already inside the standoff. Return
                # the boundary and let the envelope turn it into a full brake,
                # instead of reading the growing box height as a clear road.
                self._last_seen_ms = now_ms
                self._last_distance_m = distance
                self._last_point_blank = True
                self._predicted_threat = False
                return distance
            if closest is None or distance < closest:
                closest = distance

        if config.corridor_prediction:
            predicted = self._predicted_distance(outside, speed_mps, now_ms)
            if predicted is not None and (closest is None or predicted < closest):
                self._last_seen_ms = now_ms
                self._last_distance_m = predicted
                self._last_point_blank = self._is_point_blank(predicted)
                self._predicted_threat = True
                return predicted
            if outside is not None and self._predicted_threat:
                # The tracked object was re-evaluated and is no threat now:
                # do not coast its predicted range forward (no latch).
                self._predicted_threat = False
                self._last_seen_ms = None

        if closest is not None:
            self._last_seen_ms = now_ms
            self._last_distance_m = closest
            self._last_point_blank = self._is_point_blank(closest)
            self._predicted_threat = False
            return closest

        # A single missed detection is not a clear road: coast the last known
        # range forward by the distance travelled since it was seen. A coasted
        # predicted threat stays predicted.
        if (self._last_seen_ms is not None and self._last_distance_m is not None
                and speed_mps > 0.2
                and now_ms - self._last_seen_ms <= config.obstacle_memory_s * 1000.0):
            dt = (now_ms - self._last_seen_ms) / 1000.0
            return max(self._last_distance_m - speed_mps * dt,
                       config.camera_to_bumper_m)
        self._predicted_threat = False
        return None

    def _predicted_distance(self, outside: tuple[float, float, bool] | None,
                            speed_mps: float, now_ms: float) -> float | None:
        """Range of the nearest off-corridor object if it is walking in.

        There is no object identity, so the nearest off-corridor detection is
        tracked across frames. The track resets after ``obstacle_memory_s``
        without one. The offset at arrival comes from the bearing rate
        (``bearing_prediction``) and counts only if it is inside the corridor
        by a 97.7 % bound; the derived ``v_lat`` still has to pass the
        clamp, the minimum inward speed and the entry window.
        """
        track = self._lateral_track
        if track and now_ms - track[-1][0] > self.config.obstacle_memory_s * 1000.0:
            track.clear()
        if outside is None:
            return None
        distance, lateral, border = outside
        if not border:
            if track and track[-1][0] == now_ms:
                track.pop()
            track.append((now_ms, lateral / distance, distance))
            del track[:-LATERAL_TRACK_FRAMES]
        prediction = bearing_prediction(track, speed_mps)
        if prediction is None:
            return None
        y_pred, sigma_y, range_m = prediction
        config = self.config
        half_width = config.corridor_half_width_m
        if abs(y_pred) + BEARING_T_QUANTILE[len(track) - 2] * sigma_y >= half_width:
            return None
        v = max(speed_mps, 0.1)
        v_lat = (y_pred - lateral) * v / range_m
        v_lat = max(-MAX_LATERAL_SPEED_MPS, min(MAX_LATERAL_SPEED_MPS, v_lat))
        if predicted_in_corridor(range_m, lateral, v_lat, speed_mps, half_width,
                                 config.corridor_min_inward_mps,
                                 config.corridor_entry_window_s):
            return distance
        return None

    def _predicted_only(self, room: float | None, vis_room: float | None) -> bool:
        """The binding room comes from an object that is not in the path yet."""
        return (self._predicted_threat and room is not None
                and (vis_room is None or room <= vis_room))

    def _held_obstacle_distance(self, now_ms: float) -> float | None:
        """Last known range, kept alive across a dark frame at standstill.

        The moving case coasts the range forward for ``obstacle_memory_s``.
        This is the standstill companion: it keeps the last range long enough
        for the hold state to survive a burst of missed frames.
        """
        if self._hold_until_ms is None or self._last_distance_m is None:
            return None
        if now_ms > self._hold_until_ms:
            return None
        return self._last_distance_m

    def _extend_hold(self, now_ms: float) -> None:
        """Restart the release clock: the stopping object is still being seen."""
        self._hold_until_ms = now_ms + self.config.hold_release_s * 1000.0

    def _hold_active(self, now_ms: float) -> bool:
        return self._hold_until_ms is not None and now_ms <= self._hold_until_ms

    def _is_point_blank(self, distance_m: float) -> bool:
        return distance_m - self.config.camera_to_bumper_m < self.config.min_release_gap_m

    def _point_blank_hold(self, speed_mps: float) -> Command:
        return self._remember(Command(
            brake=1.0, state=self._hold_label(speed_mps),
            reason="hold: object lost at point-blank range",
            distance_m=self._last_distance_m, target_speed_mps=0.0,
        ))

    def _release_latch(self, now_ms: float, speed_mps: float) -> None:
        """Releases a latched brake only after the corridor stayed clear."""
        if not self._latched_emergency:
            return
        if speed_mps > 0.5 or self._last_point_blank:
            return
        if self._last_seen_ms is None:
            self._latched_emergency = False
            return
        if now_ms - self._last_seen_ms > self.config.hold_release_s * 1000.0:
            self._latched_emergency = False

    def _clear_far_latch(self, speed_mps: float, bumper_gap: float | None) -> None:
        """Drop an old emergency latch once stopped well clear of the obstacle.

        If a transient close false positive latched emergency braking and the
        vehicle slowed to <= 0.5 m/s while the real obstacle is still beyond
        ``hold_gap_m``, keeping ``_latched_emergency`` set makes the car
        accelerate until speed crosses 0.5 m/s and immediately re-latch.
        """
        if (self._latched_emergency and speed_mps <= 0.5
                and bumper_gap is not None
                and bumper_gap > self.config.hold_gap_m
                and not self._last_point_blank):
            self._latched_emergency = False

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _hold_label(speed_mps: float) -> str:
        # Still rolling under the hold brake: not yet a standstill.
        return STATE_HOLD if speed_mps < STANDSTILL_SPEED_MPS else STATE_EMERGENCY

    def _remember(self, command: Command) -> Command:
        self._last_command = command
        return command

    @property
    def last_command(self) -> Command:
        return self._last_command

    def reset(self) -> None:
        self._last_frame_ms = None
        self._last_command = Command()
        self._latched_emergency = False
        self._last_seen_ms = None
        self._last_distance_m = None
        self._last_point_blank = False
        self._hold_until_ms = None
        self._lateral_track = []
        self._predicted_threat = False
