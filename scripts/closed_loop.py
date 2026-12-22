"""Closed-loop emergency braking in CARLA.

The ego drives towards a pedestrian in its lane. A detector produces boxes, the
shared braking controller decides, and the command goes to `apply_control`.
Two detectors are available:

  --detector oracle   ground truth boxes projected from the simulator
  --detector model    a trained model (--model path), via perception.Detector

The oracle is the reference: it shows what the braking policy would achieve with
perfect perception. The model run then shows what imperfect perception costs.
Both write the same decision log and the same summary format.

Scenarios beyond the basic "standing pedestrian":

  --pedestrian standing|crossing|change_direction
  --obstacle pedestrian|none            (none measures false stops)
  --fault none|camera_silent|brake_weak|detector_miss (fault injection, see the report)
  --traffic-profile none|cautious|normal|aggressive|mixed

Usage:
    python scripts/closed_loop.py --detector oracle --speed 10 --distance 30
    python scripts/closed_loop.py --detector model --model models/best.pt \
        --speed 10 --distance 30
    python scripts/closed_loop.py --pedestrian change_direction \
        --fault camera_silent --fault-at 1.5
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import carla
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.annotation_projection import ProjectionAnnotator  # noqa: E402
from carla_utils.npc_profiles import spawn_traffic  # noqa: E402
from carla_utils.paths import run_dir  # noqa: E402
from carla_utils.world_manager import FRICTION_BY_WEATHER, WEATHER_PRESETS  # noqa: E402
from control.braking import (  # noqa: E402
    BrakingConfig,
    BrakingController,
    Command,
    STANDSTILL_SPEED_MPS,
    speed_envelope,
)
from control.log import DecisionLogger  # noqa: E402
from perception.detector import COCO_TO_PROJECT  # noqa: E402
from perception.distance import MonocularDistance  # noqa: E402
from perception.types import Box  # noqa: E402

WIDTH, HEIGHT, FOV = 1280, 720, 90.0
CAMERA_TRANSFORM = carla.Transform(
    carla.Location(x=1.5, z=2.4),
    carla.Rotation(pitch=-15.0),
)
DT = 0.05


def detection_matches(detection: Box, box, iou_threshold: float = 0.3,
                      classes: tuple[int, ...] | None = None) -> bool:
    """Does a detection correspond to the pedestrian's projected 3D box?

    The class has to agree: a sign or a car that happens to sit on the
    pedestrian's few pixels is not the pedestrian. The first version matched on
    geometry alone and reported a 59 m detection range in DenseFog, where the
    visible range is 12 m, because a spurious box landed inside the projection.

    A projected 3D box is larger than the visible 2D box, so a correct
    detection can have a low IoU with it. A detection whose centre falls inside
    the projection therefore also counts, but only when it is comparable in
    size: the centre of a truck behind the pedestrian would otherwise land
    inside it, and a 20 px blob is not a 20 px pedestrian.
    """
    if classes is not None:
        if detection.class_id not in classes:
            return False
    elif detection.class_id != box.class_id:
        return False
    width = min(detection.x2, box.x_max) - max(detection.x1, box.x_min)
    height = min(detection.y2, box.y_max) - max(detection.y1, box.y_min)
    detection_area = max(0.0, detection.x2 - detection.x1) * max(
        0.0, detection.y2 - detection.y1)
    box_area = max(0.0, box.x_max - box.x_min) * max(
        0.0, box.y_max - box.y_min)
    if width > 0.0 and height > 0.0:
        intersection = width * height
        union = detection_area + box_area - intersection
        if union > 0.0 and intersection / union >= iou_threshold:
            return True
    if box_area <= 0.0 or detection_area <= 0.0:
        return False
    centre_x = (detection.x1 + detection.x2) / 2.0
    centre_y = (detection.y1 + detection.y2) / 2.0
    if not (box.x_min <= centre_x <= box.x_max
            and box.y_min <= centre_y <= box.y_max):
        return False
    return 0.25 <= detection_area / box_area <= 4.0
def save_match_frame(path: Path, frame: np.ndarray, detection: Box, box) -> None:
    """Write the frame with the detection (green) and the projection (red),
    plus a 4x crop around them."""
    import cv2
    image = np.ascontiguousarray(frame).copy()
    cv2.rectangle(image, (int(detection.x1), int(detection.y1)),
                  (int(detection.x2), int(detection.y2)), (0, 255, 0), 1)
    cv2.rectangle(image, (int(box.x_min), int(box.y_min)),
                  (int(box.x_max), int(box.y_max)), (0, 0, 255), 1)
    cv2.imwrite(str(path), image)
    cx, cy = int((box.x_min + box.x_max) / 2), int((box.y_min + box.y_max) / 2)
    half = 60
    crop = frame[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
    if crop.size:
        cv2.imwrite(str(path.with_name(path.stem + "_crop.png")),
                    cv2.resize(np.ascontiguousarray(crop), None, fx=4, fy=4,
                               interpolation=cv2.INTER_NEAREST))


def detection_matches_strict(detection: Box, box, classes: tuple[int, ...],
                             iou_threshold: float = 0.3) -> bool:
    """IoU with the projected box only, no centre-inside rule.

    The centre rule of `detection_matches` let a false box near the vanishing
    point confirm an object 40-65 m away in fog, where the camera sees 12 m.
    """
    if detection.class_id not in classes:
        return False
    width = min(detection.x2, box.x_max) - max(detection.x1, box.x_min)
    height = min(detection.y2, box.y_max) - max(detection.y1, box.y_min)
    if width <= 0.0 or height <= 0.0:
        return False
    intersection = width * height
    union = (detection.area + (box.x_max - box.x_min) * (box.y_max - box.y_min)
             - intersection)
    return union > 0.0 and intersection / union >= iou_threshold


WALKER_SPEED_MPS = 1.4
# sudden_stand: how long the walker stays inside the ego corridor, and
# the entry timing that puts the ego 25 m out when it arrives there.
SUDDEN_STAND_HOLD_S = 2.0
SUDDEN_STAND_ENTRY_TTC_S = 1.8
TURN_AFTER_S = 1.5

# Geometry of the ego used to turn a centre-to-centre gap into the distance a
# grader would measure: bumper to pedestrian. A Tesla Model 3 is 4.7 m long, so
# the bumper sits 2.4 m in front of the actor origin; a walker is about 0.3 m
# across. Contact therefore happens at a centre gap of ~2.7 m, which is why a
# "3 m stopping margin" in the old table left almost nothing.
EGO_HALF_LENGTH_M = 2.4
PED_RADIUS_M = 0.3

# Run-up: the ego accelerates to the target speed *before* the pedestrian is
# spawned, so the encounter happens at the speed the table claims. Starting from
# rest over 25 m meant the "10" and "15 m/s" rows were both measured at ~6.5 m/s.
RUNUP_ACCEL_MPS2 = 3.0

# Visibility range used by the speed governor, per weather preset. This is the
# simulator's fog setting, not a measurement: the report must call it a
# visibility oracle.
WEATHER_VISIBILITY_M = {"DenseFog": 15.0}


@dataclass
class Scenario:
    """One closed-loop run. Everything that affects the outcome is here."""

    detector: str = "oracle"
    model: str | None = None
    coco_weights: bool = False
    # Inference resolution. The detector's detection range is the binding
    # constraint on safe speed, and 640 is one of the two levers (the other is
    # training data), so the loop has to be able to run both.
    image_size: int = 640
    # Which GPU the detector uses. None means device 0, which is where a
    # training run may already be living; a batch on another GPU must pass it.
    detector_device: str | None = None
    # The loop ran at the Detector default (0.25) while the report and the
    # real-image evaluation used 0.45, so the two were not measuring the same
    # system. 0.45 is the documented deployed threshold.
    confidence: float = 0.45
    speed: float = 10.0
    distance: float = 30.0
    map: str = "Town01"
    weather: str = "ClearNoon"
    pedestrian: str = "standing"
    obstacle: str = "pedestrian"
    fault: str = "none"
    fault_at: float = 2.0
    brake_scale: float = 0.3
    # Detector-miss fault: the camera keeps delivering frames but the detector
    # returns nothing for `miss_seconds`. With `fault_gap` set the window opens
    # at the first tick where the pedestrian is that far ahead, which is a
    # reproducible place to start a blackout; without it the window opens at
    # `fault_at`.
    miss_seconds: float = 0.5
    fault_gap: float | None = None
    traffic_profile: str = "none"
    traffic_count: int = 0
    max_seconds: float = 30.0
    seed: int = 42
    out: str | None = None
    # Occluded-pedestrian scenario only. The van is parked on the ego's path
    # this many metres in front of the pedestrian, so it hides the pedestrian
    # from the camera. The pedestrian starts walking when the ego gets closer
    # than `trigger_distance_m`.
    occluder_offset_m: float = 4.0
    # Control arm: the same walker at the same trigger, with no van in front of it.
    no_occluder: bool = False
    lateral_offset_m: float = 3.0
    trigger_distance_m: float = 18.0
    # Step-out scenario only. When set, the walker starts so that it reaches
    # the edge of the driving corridor this many seconds before the ego would
    # reach it, whatever the kerb distance and speed; once started it keeps
    # walking. Without it the distance trigger above is used.
    stepout_entry_ttc_s: float | None = None
    # sudden_stand: seconds the walker stands inside the corridor.
    stand_seconds: float = SUDDEN_STAND_HOLD_S
    # Which walker blueprint: None keeps the first one (every earlier run),
    # "random" draws one per seed from the whole library.
    pedestrian_blueprint: str | None = None
    # Save the camera frame (BGR, boxes drawn) when the object counter first
    # confirms, so a confirmation can be checked by eye.
    save_first_object_frame: bool = False
    # Which braking policy to run. "envelope" is the fixed one; "ttc" reproduces
    # the frozen 108-run table, defects included.
    policy: str = "envelope"
    # "initial" drives the ego up to the target speed before the pedestrian is
    # spawned; "off" starts from rest, which is what the old runs did and what
    # made the speed axis meaningless.
    runup: str = "initial"
    visibility_m: float | None = None
    # Occlusion/eval variant: stop and stay stopped once the pedestrian is
    # behind the ego, so a run no longer ends with a scenery collision after a
    # successful pass and pollute the collision count.
    stop_after_pass: bool = False
    hold_after_stop_s: float = 3.0
    ego_half_width_m: float = 1.08
    # Corridor used by the braking policy. Defaults to the swept width
    # (1.08 ego + 0.3 pedestrian); --corridor exists so the old value can be
    # reproduced in an A/B run.
    corridor_half_width_m: float = 1.4
    # Predictive corridor (BrakingConfig.corridor_prediction); off for the
    # frozen tables.
    corridor_prediction: bool = False
    # None means "take it from the weather preset"; a number overrides it, so a
    # dry-grip run can be repeated on purpose.
    tire_friction: float | None = None
    # Autopilot mode: the Traffic Manager follows the lane and the policy only
    # brakes. The scripted lane follower cannot hold a 10 m/s route through a
    # town (it hits poles and traffic lights), and false stops must not be
    # measured by a driver that cannot stay on the road.
    ego_autopilot: bool = False
    latency_ms: float = 0.0
    # Range the braking policy receives: "mono" (min of height prior and ground
    # plane), "truth" (simulator geometry), "stereo" (truth plus the stereo
    # depth error of baseline stereo_baseline_m). Truth falls back to mono for
    # a model detection that does not match the walker. "stereo_cam" measures
    # it from a second RGB camera stereo_baseline_m to the right (images only).
    range_source: str = "mono"
    stereo_baseline_m: float = 0.5
    # Speedometer error seen by the policy only: v * (1 + bias) + N(0, noise).
    speed_bias: float = 0.0
    speed_noise_mps: float = 0.0
    # Occluded scenario: park this blueprint instead of the van list.
    occluder_blueprint: str | None = None

    @property
    def slug(self) -> str:
        parts = [
            self.detector,
            f"v{self.speed:g}",
            f"d{self.distance:g}",
            self.weather,
            self.pedestrian if self.obstacle == "pedestrian" else "no-obstacle",
        ]
        if self.fault != "none":
            parts.append(self.fault)
        if self.traffic_profile != "none":
            parts.append(f"traffic-{self.traffic_profile}")
        if self.corridor_prediction:
            parts.append("predict")
        return "_".join(parts).replace(" ", "-")


def parse_args(argv: list[str] | None = None) -> Scenario:
    parser = argparse.ArgumentParser(description="Closed-loop braking in CARLA")
    parser.add_argument("--detector", choices=("oracle", "model"), default="oracle")
    parser.add_argument("--model", default=None)
    parser.add_argument("--coco-weights", action="store_true", default=False,
                        help="model file is stock COCO YOLO; remap its class ids "
                             "onto the project's five classes")
    parser.add_argument("--imgsz", dest="image_size", type=int, default=640,
                        help="inference resolution; 640 is the training default, "
                             "1280 is the only other lever on detection range")
    parser.add_argument("--detector-device", default=None,
                        help="GPU for the detector, e.g. cuda:1; default is 0")
    parser.add_argument("--confidence", type=float, default=0.45,
                        help="detector confidence threshold; the report and the "
                             "KITTI evaluation use 0.45")
    parser.add_argument("--speed", type=float, default=10.0, help="Target speed, m/s")
    parser.add_argument("--distance", type=float, default=30.0,
                        help="Initial pedestrian distance, m")
    parser.add_argument("--map", default="Town01")
    parser.add_argument("--weather", default="ClearNoon")
    parser.add_argument("--pedestrian", choices=("standing", "crossing", "change_direction",
                                                "occluded", "stepout", "sudden_stand"),
                        default="standing")
    parser.add_argument("--obstacle", choices=("pedestrian", "none"), default="pedestrian")
    parser.add_argument("--fault",
                        choices=("none", "camera_silent", "brake_weak",
                                 "detector_miss"),
                        default="none")
    parser.add_argument("--miss-seconds", type=float, default=0.5,
                        help="blackout length for --fault detector_miss")
    parser.add_argument("--fault-gap", type=float, default=None,
                        help="open the detector_miss window when the pedestrian "
                             "is this far ahead (metres); default is --fault-at")
    parser.add_argument("--fault-at", type=float, default=2.0,
                        help="Seconds after the start when the fault begins")
    parser.add_argument("--brake-scale", type=float, default=0.3,
                        help="Brake command multiplier for --fault brake_weak")
    parser.add_argument("--traffic-profile",
                        choices=("none", "cautious", "normal", "aggressive", "mixed"),
                        default="none")
    parser.add_argument("--traffic-count", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", choices=("envelope", "proportional", "ttc"), default="envelope",
                        help="envelope is the fixed policy; ttc reproduces the "
                             "frozen 108-run table")
    parser.add_argument("--runup", choices=("initial", "off"), default="initial",
                        help="initial accelerates to the target speed before the "
                             "pedestrian is spawned; off starts from rest")
    parser.add_argument("--visibility", dest="visibility_m", type=float, default=None,
                        help="visibility range for the speed governor, m; "
                             "defaults to the weather preset (DenseFog 15 m)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--save-first-object-frame", action="store_true", default=False)
    parser.add_argument("--pedestrian-blueprint", default=None,
                        help="walker blueprint id, or 'random' to draw one per seed")
    parser.add_argument("--stepout-entry-ttc", dest="stepout_entry_ttc_s", type=float,
                        default=None,
                        help="stepout: seconds before the ego arrives at which the "
                             "walker reaches the corridor edge")
    parser.add_argument("--trigger-distance", dest="trigger_distance_m", type=float,
                        default=18.0,
                        help="occluded/stepout: ego distance at which the walker "
                             "starts walking, i.e. the emergence timing")
    parser.add_argument("--no-occluder", dest="no_occluder", action="store_true",
                        default=False,
                        help="occluded: spawn the walker without the van, as a control")
    parser.add_argument("--occluder-offset", dest="occluder_offset_m", type=float,
                        default=4.0,
                        help="occluded: metres the van is parked in front of the walker")
    parser.add_argument("--lateral-offset", dest="lateral_offset_m", type=float,
                        default=3.0,
                        help="occluded: metres the walker stands from the ego lane axis")
    parser.add_argument("--corridor", dest="corridor_half_width_m", type=float,
                        default=1.4,
                        help="lateral half-width of the driving corridor, m")
    parser.add_argument("--corridor-prediction", action="store_true", default=False,
                        help="also brake for objects predicted to walk into the corridor")
    parser.add_argument("--stop-after-pass", action="store_true", default=False,
                        help="brake to a standstill once the pedestrian is behind the ego")
    parser.add_argument("--tire-friction", type=float, default=None,
                        help="override the weather's tire_friction (CARLA PhysX value)")
    parser.add_argument("--ego-autopilot", action="store_true", default=False,
                        help="let the Traffic Manager drive; the policy only brakes")
    parser.add_argument("--latency-ms", dest="latency_ms", type=float, default=0.0,
                        help="command latency injection, ms")
    parser.add_argument("--range-source", choices=("mono", "truth", "stereo", "stereo_cam"),
                        default="mono",
                        help="range handed to the braking policy: monocular, "
                             "simulator truth, truth with stereo noise, or a real "
                             "two-camera disparity match")
    parser.add_argument("--stereo-baseline", dest="stereo_baseline_m", type=float,
                        default=0.5, help="stereo baseline for --range-source "
                                          "stereo/stereo_cam, m")
    parser.add_argument("--speed-bias", type=float, default=0.0,
                        help="policy sees speed * (1 + bias)")
    parser.add_argument("--speed-noise", dest="speed_noise_mps", type=float,
                        default=0.0, help="Gaussian sigma on the policy's speed, m/s")
    parser.add_argument("--occluder-blueprint", default=None,
                        help="occluded: vehicle blueprint to park instead of the van")
    args = parser.parse_args(argv)
    return Scenario(**vars(args))


# Focal length of the closed-loop camera (1280 px, 90 degrees), used by the
# stereo error model sigma_Z = Z^2 * sigma_d / (f * B) with sigma_d = 0.25 px.
STEREO_FOCAL_PX = 640.0
STEREO_DISPARITY_SIGMA_PX = 0.25


def policy_range(source: str, true_range_m: float, true_lateral_m: float,
                 baseline_m: float, rng: random.Random) -> tuple[float, float] | None:
    """``(range, lateral)`` the policy receives instead of the monocular
    estimate, or None to keep the monocular one."""
    if source == "mono" or true_range_m <= 0.0:
        return None
    if source == "truth":
        return true_range_m, true_lateral_m
    sigma = (true_range_m ** 2 * STEREO_DISPARITY_SIGMA_PX
             / (STEREO_FOCAL_PX * baseline_m))
    noisy = true_range_m + rng.gauss(0.0, sigma)
    # Stereo X = (u - cx) * Z / f: the lateral scales with the measured range.
    return noisy, true_lateral_m * noisy / true_range_m


# stereo_cam: Z (along the optical axis) bounds of the disparity search, and the
# lowest TM_CCOEFF_NORMED peak accepted; anything else falls back to mono.
STEREO_RANGE_M = (2.0, 120.0)
STEREO_MIN_SCORE = 0.7


def subpixel_peak(left: float, centre: float, right: float) -> float:
    """Offset of the vertex of the parabola through (-1, l), (0, c), (1, r)."""
    denom = left - 2.0 * centre + right
    return 0.0 if denom >= 0.0 else 0.5 * (left - right) / denom


def stereo_disparity(left_gray: np.ndarray, right_gray: np.ndarray, box,
                     baseline_m: float, focal_px: float = STEREO_FOCAL_PX,
                     range_m: tuple[float, float] = STEREO_RANGE_M,
                     min_score: float = STEREO_MIN_SCORE) -> float | None:
    """Disparity u_left - u_right of ``box`` (left image) in px, or None.

    The template is the central half-width strip of the box, searched along
    the same rows of the right image over the disparities of ``range_m``.
    None: box too small or flat, peak below ``min_score`` or on the window edge.
    """
    import cv2
    height, width = left_gray.shape
    y1, y2 = max(0, int(box.y1)), min(height, int(math.ceil(box.y2)))
    x1, x2 = max(0, int(box.x1)), min(width, int(math.ceil(box.x2)))
    sx1, sx2 = x1 + (x2 - x1) // 4, x2 - (x2 - x1) // 4
    if y2 - y1 < 4 or sx2 - sx1 < 3:
        return None
    template = left_gray[y1:y2, sx1:sx2]
    if float(template.std()) < 2.0:
        return None
    d_min = focal_px * baseline_m / range_m[1]
    d_max = focal_px * baseline_m / range_m[0]
    # Template left edge in the right image is sx1 - d; one px margin each side
    # so a peak at the true window edge can still be refined.
    lo = max(0, int(math.floor(sx1 - d_max)) - 1)
    hi = min(width - (sx2 - sx1), int(math.ceil(sx1 - d_min)) + 1)
    if hi - lo < 2:
        return None
    scores = cv2.matchTemplate(right_gray[y1:y2, lo:hi + sx2 - sx1], template,
                               cv2.TM_CCOEFF_NORMED)[0]
    peak = int(np.argmax(scores))
    if (not math.isfinite(float(scores[peak])) or scores[peak] < min_score
            or peak == 0 or peak == len(scores) - 1):
        return None
    disparity = sx1 - (lo + peak + subpixel_peak(
        float(scores[peak - 1]), float(scores[peak]), float(scores[peak + 1])))
    return disparity if d_min <= disparity <= d_max else None


def stereo_range(disparity_px: float, row_px: float, col_px: float,
                 baseline_m: float, focal_px: float = STEREO_FOCAL_PX,
                 pitch_deg: float = -CAMERA_TRANSFORM.rotation.pitch,
                 cx: float = WIDTH / 2.0, cy: float = HEIGHT / 2.0) -> tuple[float, float]:
    """``(forward, lateral)`` in the ego frame from a disparity.

    Z = f B / d is along the optical axis, pitched down by ``pitch_deg``; the
    image row's ray Y = (v - cy) Z / f points down-and-back, so the horizontal
    forward range is Z cos(p) - Y sin(p). Lateral X = (u - cx) Z / f is level.
    """
    z = focal_px * baseline_m / disparity_px
    pitch = math.radians(pitch_deg)
    forward = z * (math.cos(pitch) - (row_px - cy) / focal_px * math.sin(pitch))
    return forward, (col_px - cx) * z / focal_px


def _gray(image) -> np.ndarray:
    import cv2
    raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((HEIGHT, WIDTH, 4))
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)


def policy_speed(speed_mps: float, bias: float, noise_mps: float,
                 rng: random.Random) -> float:
    """Ego speed as the braking policy sees it; the defaults return it unchanged."""
    if noise_mps > 0.0:
        return max(0.0, speed_mps * (1.0 + bias) + rng.gauss(0.0, noise_mps))
    return speed_mps * (1.0 + bias)


# ── World setup ─────────────────────────────────────────────────────────────

def delayed_command(pending: list[tuple[float, object]], now_s: float,
                    latency_s: float):
    """Return the newest command whose timestamp is at least latency_s old,
    and drop every entry older than the returned one."""
    cutoff = now_s - latency_s + 1e-9
    chosen_idx = None
    for idx, (t_s, _) in enumerate(pending):
        if t_s <= cutoff:
            chosen_idx = idx
    if chosen_idx is None:
        return None
    del pending[:chosen_idx]
    return pending[0][1]


def miss_state(elapsed: float, started: float | None, miss_seconds: float,
               longitudinal: float | None, fault_gap: float | None,
               fault_at: float) -> tuple[float | None, bool]:
    """Advance the ``detector_miss`` window.

    Returns the time the window opened (unchanged once set) and whether the
    detector is blind on this tick. With ``fault_gap`` the window opens the
    first time the pedestrian is within that distance ahead, so the blackout
    lands at the same place on every run regardless of the run-up.
    """
    if started is None:
        if fault_gap is None:
            if elapsed >= fault_at:
                started = elapsed
        elif longitudinal is not None and 0.0 < longitudinal <= fault_gap:
            started = elapsed
    blind = started is not None and elapsed < started + miss_seconds
    return started, blind


def get_traffic_manager(client: carla.Client, seed: int):
    for port in range(8000, 8050):
        try:
            manager = client.get_trafficmanager(port)
            manager.set_random_device_seed(seed)
            return manager, port
        except RuntimeError as error:
            if "bind error" in str(error):
                continue
            raise
    raise RuntimeError("no free Traffic Manager port in 8000-8050")


def load_world(client: carla.Client, scenario: Scenario):
    settings = client.get_world().get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    client.get_world().apply_settings(settings)

    manager, port = get_traffic_manager(client, scenario.seed)
    world = client.load_world(scenario.map, reset_settings=False)
    world.set_weather(WEATHER_PRESETS[scenario.weather])
    manager.set_synchronous_mode(True)
    return world, manager, port


def lane_is_straight(world: carla.World, point: carla.Transform,
                     distance_m: float, max_angle_deg: float = 6.0,
                     step_m: float = 5.0) -> bool:
    """True when the lane keeps its heading for ``distance_m``.

    On a bend the pedestrian placed ``distance_m`` straight ahead is projected
    onto a different lane, so the ego passes it several metres to the side and
    the run records a "clear road" that never met the walker.
    """
    waypoint = world.get_map().get_waypoint(point.location, project_to_road=True)
    if waypoint is None:
        return False
    reference = waypoint.transform.get_forward_vector()
    travelled = 0.0
    while travelled < distance_m:
        following = waypoint.next(step_m)
        if not following:
            return False
        waypoint = following[0]
        travelled += step_m
        heading = waypoint.transform.get_forward_vector()
        dot = max(-1.0, min(1.0, heading.x * reference.x
                            + heading.y * reference.y))
        if math.degrees(math.acos(dot)) > max_angle_deg:
            return False
    return True


def spawn_ego(world: carla.World, library: carla.BlueprintLibrary,
              seed: int, straight_for_m: float = 0.0):
    blueprint = library.find("vehicle.tesla.model3")
    spawn_points = list(world.get_map().get_spawn_points())
    random.Random(seed).shuffle(spawn_points)
    fallback = None
    for point in spawn_points:
        if straight_for_m > 0.0 and not lane_is_straight(world, point, straight_for_m):
            continue
        ego = world.try_spawn_actor(blueprint, point)
        if ego is not None:
            return ego, point
        if fallback is None:
            fallback = point
    if fallback is not None:
        # No straight enough lane under this seed; take what we can and let the
        # lateral guard below reject the run instead of faking a clear road.
        ego = world.try_spawn_actor(blueprint, fallback)
        if ego is not None:
            return ego, fallback
    raise RuntimeError("could not spawn the ego vehicle")


def runup_distance_m(speed_mps: float) -> float:
    """Road needed to reach ``speed_mps`` from rest at the run-up acceleration."""
    return speed_mps ** 2 / (2.0 * RUNUP_ACCEL_MPS2)


def drive_to_speed(world: carla.World, ego: carla.Actor, target_mps: float,
                   timeout_s: float = 15.0) -> carla.Transform:
    """Accelerates the ego to ``target_mps`` and returns its new transform."""
    ticks = int(timeout_s / DT)
    for _ in range(ticks):
        if speed_of(ego) >= target_mps * 0.98:
            break
        ego.apply_control(carla.VehicleControl(
            throttle=0.85, steer=steer_towards(world, ego)))
        world.tick()
    ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0))
    return ego.get_transform()


def choose_walker_blueprint(blueprint_ids: list[str], choice: str | None,
                            seed: int, child_ids: list[str] | None = None) -> str:
    """Pick a walker blueprint id: the first, a named one, or one per seed
    ("random" from all, "random-child" from the child blueprints).

    The default is the first in LIBRARY order, not sorted order: that is what
    every run before the choice existed used (walker.pedestrian.0013 on
    0.9.15, a child model). Sorting it picked 0001, an adult, and silently
    changed the walker of the reruns of 2026-11-13 and 14."""
    if choice is None:
        return blueprint_ids[0]
    ids = sorted(blueprint_ids)
    if choice == "random":
        return random.Random(seed).choice(ids)
    if choice == "random-child":
        if not child_ids:
            raise ValueError("no child walker blueprints in this library")
        return random.Random(seed).choice(sorted(child_ids))
    if choice not in ids:
        raise ValueError(f"unknown walker blueprint {choice}")
    return choice


def spawn_pedestrian(world: carla.World, library: carla.BlueprintLibrary,
                     ego_point: carla.Transform, distance: float,
                     lateral_offset_m: float = 0.0, sidewalk: bool = False,
                     blueprint_id: str | None = None):
    # Straight ahead of the ego, then projected onto the road. Walking the lane
    # instead (waypoint.next) looked more robust but silently placed the walker
    # on another branch at a junction: the ego passed it 10 m to the side and
    # the run recorded a "clear road" instead of an encounter.
    forward = ego_point.get_forward_vector()
    right = ego_point.get_right_vector()
    target = ego_point.location + carla.Location(
        x=forward.x * distance + right.x * lateral_offset_m,
        y=forward.y * distance + right.y * lateral_offset_m,
        z=0.0,
    )
    if sidewalk:
        # A walker on the pavement: snap to the sidewalk, not to the nearest
        # driving lane, which is where project_to_road would put it.
        waypoint = world.get_map().get_waypoint(
            target, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
        if waypoint is None:
            raise RuntimeError("no sidewalk next to the ego lane at this distance")
    else:
        waypoint = world.get_map().get_waypoint(target, project_to_road=True)
    location = waypoint.transform.location + carla.Location(z=0.2)
    # project_to_road snaps to the nearest lane centre, which silently deletes
    # a kerbside offset: the occlusion scenario then placed the pedestrian in
    # the ego's lane and measured nothing. Refuse the run instead.
    offset = location - ego_point.location
    achieved = (offset.x * right.x + offset.y * right.y)
    if lateral_offset_m >= 1.0 and achieved < 0.5 * lateral_offset_m:
        raise RuntimeError(
            f"pedestrian lateral offset collapsed from {lateral_offset_m:.1f} m "
            f"to {achieved:.1f} m by project_to_road; this map has no usable "
            "kerb at the requested distance")

    blueprint = (library.find(blueprint_id) if blueprint_id is not None
                 else library.filter("walker.pedestrian.*")[0])
    if blueprint.has_attribute("is_invincible"):
        blueprint.set_attribute("is_invincible", "false")
    pedestrian = world.try_spawn_actor(
        blueprint, carla.Transform(location, waypoint.transform.rotation)
    )
    if pedestrian is None:
        raise RuntimeError("could not spawn the pedestrian")
    return pedestrian


OCCLUDER_BLUEPRINTS = (
    "vehicle.carlamotors.carlacola",
    "vehicle.mercedes.sprinter",
    "vehicle.ford.crown",
)


def spawn_occluder(world: carla.World, library: carla.BlueprintLibrary,
                   ego_point: carla.Transform, distance: float,
                   lateral_offset_m: float,
                   blueprints: tuple[str, ...] = OCCLUDER_BLUEPRINTS):
    """Parks a large vehicle between the ego camera and the pedestrian.

    It is placed slightly closer to the lane than the pedestrian's start
    position, so the line of sight from the camera to the pedestrian passes
    through the body of the van. Without that the pedestrian is visible from the
    first frame and the scenario measures nothing.
    """
    forward = ego_point.get_forward_vector()
    right = ego_point.get_right_vector()
    target = ego_point.location + carla.Location(
        x=forward.x * distance + right.x * lateral_offset_m,
        y=forward.y * distance + right.y * lateral_offset_m,
        z=0.0,
    )
    waypoint = world.get_map().get_waypoint(target, project_to_road=True)
    kerbside = waypoint.transform.location - ego_point.location
    achieved = kerbside.x * right.x + kerbside.y * right.y
    if abs(lateral_offset_m) >= 1.0 and abs(achieved) < 0.5 * abs(lateral_offset_m):
        raise RuntimeError(
            f"occluder lateral offset collapsed from {lateral_offset_m:.1f} m to "
            f"{achieved:.1f} m; it would park in the ego's lane and the run "
            "would measure a stopped car, not an occluded pedestrian")

    for name in blueprints:
        try:
            blueprint = library.find(name)
        except IndexError:
            continue
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", "occluder")
        transform = carla.Transform(waypoint.transform.location,
                                    waypoint.transform.rotation)
        transform.location.z += 0.3
        actor = world.try_spawn_actor(blueprint, transform)
        if actor is not None:
            actor.set_autopilot(False)
            actor.apply_control(carla.VehicleControl(hand_brake=True))
            return actor
    raise RuntimeError(
        "could not spawn the occluding van; the occlusion scenario needs one of "
        f"{blueprints} and none could be placed at the kerb"
    )


def stepout_should_start(longitudinal_m: float, lateral_m: float, speed_mps: float,
                         corridor_half_width_m: float, entry_ttc_s: float) -> bool:
    """Start a step-out so the walker reaches the corridor edge `entry_ttc_s`
    before the ego reaches the walker.

    Kept pure so the timing can be tested without a simulator.
    """
    if longitudinal_m <= 0.0 or speed_mps <= 0.1:
        return False
    walk_s = max(0.0, abs(lateral_m) - corridor_half_width_m) / WALKER_SPEED_MPS
    return longitudinal_m / speed_mps <= walk_s + entry_ttc_s


def sudden_stand_behaviour(started: bool, in_corridor: bool,
                           inside_s: float | None,
                           hold_s: float = SUDDEN_STAND_HOLD_S) -> str:
    """Step into the lane, stand still inside it for ``hold_s``, then leave.

    ``inside_s`` is the time already spent inside the corridor, None until the
    walker gets there. Kept pure so the 2 s hold is tested without a simulator.
    """
    if not started:
        return "standing"
    if not in_corridor:
        return "step_in" if inside_s is None else "retreat"
    if inside_s is None or inside_s < hold_s:
        return "standing"
    return "retreat"


def lane_step(right: carla.Vector3D, lateral_m: float | None,
              away: bool = False) -> carla.Vector3D:
    """Unit direction that moves a walker towards the lane axis, or away from it."""
    sign = -1.0 if (lateral_m or 0.0) > 0.0 else 1.0
    if away:
        sign = -sign
    return carla.Vector3D(right.x * sign, right.y * sign, 0.0)


def spawn_lateral_limit(scenario) -> float:
    """How far to the side of the ego lane the spawned walker may stand.

    A walker in the lane must be within 2 m of its axis. A walker that starts
    on the pavement stands beside the lane by design.
    """
    if scenario.pedestrian == "occluded":
        return scenario.lateral_offset_m + 2.0
    if scenario.pedestrian == "sudden_stand":
        # Same sidewalk placement as stepout: the walker has to start outside
        # the corridor, otherwise the "step in" never happens.
        return 7.0
    if scenario.pedestrian == "stepout":
        # The walker is snapped to the sidewalk centre, which on Town01 sits
        # 5-6 m from the lane axis; anything further is another street.
        return 7.0
    return 2.0


def occluded_behaviour(longitudinal_m: float, trigger_distance_m: float) -> str:
    """Standing until the ego is within the trigger distance, then walking.

    Kept pure so the trigger can be tested without a simulator.
    """
    if 0.0 < longitudinal_m <= trigger_distance_m:
        return "occluded_walk"
    return "standing"


def drive_pedestrian(pedestrian: carla.Actor, behaviour: str, elapsed_s: float,
                     forward: carla.Vector3D, right: carla.Vector3D,
                     lateral_m: float | None = None) -> None:
    """Moves the pedestrian without the AI controller, so the path is exact."""
    if behaviour == "standing":
        pedestrian.apply_control(carla.WalkerControl(
            direction=forward, speed=0.0, jump=False))
        return
    if behaviour == "crossing":
        direction = right
    elif behaviour == "occluded_walk":
        # Steps off the right-hand kerb into the lane, i.e. against the ego's
        # right vector.
        direction = carla.Vector3D(-right.x, -right.y, 0.0)
    elif behaviour == "change_direction":
        direction = forward if elapsed_s < TURN_AFTER_S else right
    elif behaviour == "step_in":
        direction = lane_step(right, lateral_m)
    elif behaviour == "retreat":
        direction = lane_step(right, lateral_m, away=True)
    else:
        raise ValueError(f"unknown pedestrian behaviour: {behaviour}")
    pedestrian.apply_control(carla.WalkerControl(
        direction=direction, speed=WALKER_SPEED_MPS, jump=False))


def speed_of(actor: carla.Actor) -> float:
    velocity = actor.get_velocity()
    return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)


def friction_for_weather(weather: str, override: float | None = None) -> float:
    """Tyre friction used by the run: the weather preset unless overridden.

    CARLA's ``tire_friction`` is a PhysX coefficient, not a road-surface μ; its
    default is 2.0. The collection code already lowers it per weather, and
    before this the closed loop did not, so HardRain there was a perception
    condition with dry grip. The value is recorded in the summary so a table
    can say which grip a stopping distance was measured at.
    """
    if override is not None:
        return float(override)
    return float(FRICTION_BY_WEATHER.get(weather, 2.0))


def apply_tire_friction(world: carla.World, friction: float) -> int:
    """Sets ``tire_friction`` on every vehicle currently in the world."""
    count = 0
    for actor in world.get_actors().filter("vehicle.*"):
        try:
            physics = actor.get_physics_control()
            for wheel in physics.wheels:
                wheel.tire_friction = friction
            actor.apply_physics_control(physics)
            count += 1
        except RuntimeError:
            continue
    return count


def walker_in_corridor(lateral_m: float, longitudinal_m: float,
                       half_width_m: float) -> bool:
    """Ahead of the ego and within the corridor the controller brakes on."""
    return abs(lateral_m) <= half_width_m and longitudinal_m > 0.0


def bumper_gap(longitudinal_m: float) -> float:
    """Bumper-to-pedestrian distance from a centre-to-centre longitudinal gap."""
    return longitudinal_m - EGO_HALF_LENGTH_M - PED_RADIUS_M


def max_decel_over_window(samples: list[tuple[float, float]],
                          window_s: float = 0.5,
                          min_speed_mps: float = 0.5) -> float:
    """Largest mean deceleration sustained over ``window_s`` seconds.

    The per-tick difference is dominated by the brake curve's first tick and by
    the standstill clamp: it reported 20-25 m/s^2, more than the measured brake
    curve delivers. Windows that end at a standstill are skipped for the same
    reason: the last half second before zero is the clamp, not the brakes.
    """
    best = 0.0
    for index, (time_i, speed_i) in enumerate(samples):
        if speed_i < min_speed_mps:
            continue
        for time_j, speed_j in samples[:index]:
            if time_i - time_j >= window_s:
                best = max(best, (speed_j - speed_i) / (time_i - time_j))
    return best


def ego_frame_gap(ego: carla.Actor, target: carla.Actor) -> tuple[float, float]:
    """Longitudinal and lateral offset of `target` in the ego frame."""
    transform = ego.get_transform()
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()
    offset = target.get_location() - transform.location
    longitudinal = offset.x * forward.x + offset.y * forward.y
    lateral = offset.x * right.x + offset.y * right.y
    return longitudinal, lateral


def steer_towards(world: carla.World, ego: carla.Actor,
                  lookahead_m: float = 8.0) -> float:
    """Pure-pursuit steering towards the road centreline.

    The braking policy only decides throttle and brake. Without steering the ego
    leaves the road on the first curve, which turns a "clear road" control run
    into a wall collision. A short lookahead is enough to stay in lane.
    """
    transform = ego.get_transform()
    forward = transform.get_forward_vector()
    target = transform.location + carla.Location(
        x=forward.x * lookahead_m, y=forward.y * lookahead_m, z=0.0)
    waypoint = world.get_map().get_waypoint(target, project_to_road=True)
    if waypoint is None:
        return 0.0
    offset = waypoint.transform.location - transform.location
    cross = forward.x * offset.y - forward.y * offset.x
    dot = forward.x * offset.x + forward.y * offset.y
    angle = math.atan2(cross, dot)
    return max(-0.5, min(0.5, angle * 1.2))


# ── One scenario ────────────────────────────────────────────────────────────

def run_scenario(client: carla.Client, scenario: Scenario,
                 out_dir: Path | None = None) -> dict:
    # The run-up and the visibility range change what the run measures, so they
    # are resolved before the scenario is written: the directory name and the
    # scenario.json then describe the run that actually happened.
    if scenario.visibility_m is None:
        scenario.visibility_m = WEATHER_VISIBILITY_M.get(scenario.weather)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = (Path(scenario.out) if scenario.out
                   else run_dir(f"closed_loop_{scenario.slug}_{stamp}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scenario.json").write_text(json.dumps(asdict(scenario), indent=2))

    world, traffic_manager, tm_port = load_world(client, scenario)
    library = world.get_blueprint_library()

    ego, ego_point = spawn_ego(
        world, library, scenario.seed,
        straight_for_m=(scenario.distance + 10.0
                        + runup_distance_m(scenario.speed)))
    if scenario.ego_autopilot:
        # The Traffic Manager keeps the lane; the policy is an AEB layer on top.
        ego.set_autopilot(True, tm_port)
        try:
            traffic_manager.set_desired_speed(ego, scenario.speed)
        except AttributeError:
            traffic_manager.vehicle_percentage_speed_difference(ego, 0.0)
        # A freshly spawned actor reports (0, 0, 0) until the world ticks; the
        # pedestrian would then be placed relative to the map origin.
        world.tick()
        ego_point = ego.get_transform()
    elif scenario.runup == "initial" and scenario.speed > 0.0:
        ego_point = drive_to_speed(world, ego, scenario.speed)
    pedestrian = None
    occluder = None
    walker_bps = list(library.filter("walker.pedestrian.*"))
    walker_ids = [bp.id for bp in walker_bps]
    child_ids = [bp.id for bp in walker_bps
                 if bp.has_attribute("age") and bp.get_attribute("age").as_str() == "child"]
    walker_id = choose_walker_blueprint(walker_ids, scenario.pedestrian_blueprint,
                                        scenario.seed, child_ids)
    walker_is_child = False
    try:
        walker_bp = library.find(walker_id)
        walker_is_child = (walker_bp.has_attribute("age")
                           and walker_bp.get_attribute("age").as_str() == "child")
    except (IndexError, RuntimeError):
        pass
    if scenario.obstacle == "pedestrian":
        if scenario.pedestrian == "occluded":
            # blueprint_id: --pedestrian-blueprint used to be ignored here, while
            # the summary recorded it. The default (None) is the same first walker.
            pedestrian = spawn_pedestrian(
                world, library, ego_point, scenario.distance,
                lateral_offset_m=scenario.lateral_offset_m, blueprint_id=walker_id)
            occluder = None if scenario.no_occluder else spawn_occluder(
                world, library, ego_point,
                scenario.distance - scenario.occluder_offset_m,
                lateral_offset_m=scenario.lateral_offset_m - 0.5,
                blueprints=((scenario.occluder_blueprint,)
                            if scenario.occluder_blueprint else OCCLUDER_BLUEPRINTS))
        elif scenario.pedestrian in ("stepout", "sudden_stand"):
            pedestrian = spawn_pedestrian(
                world, library, ego_point, scenario.distance,
                lateral_offset_m=scenario.lateral_offset_m, sidewalk=True,
                blueprint_id=walker_id)
        else:
            pedestrian = spawn_pedestrian(world, library, ego_point, scenario.distance,
                                          blueprint_id=walker_id)

        # A pedestrian projected onto a different lane turns the run into a
        # "clear road" that looks like a success. Refuse that run instead.
        # A newly spawned walker reports (0, 0, 0) until the world ticks once;
        # reading it before that tick made the guard reject every run with
        # "spawned -57 m off the ego lane".
        world.tick()
        _, lateral = ego_frame_gap(ego, pedestrian)
        if abs(lateral) > spawn_lateral_limit(scenario):
            walker = pedestrian.get_location()
            ego_location = ego.get_location()
            raise RuntimeError(
                f"pedestrian spawned {lateral:.1f} m off the ego lane "
                f"(walker {walker.x:.1f},{walker.y:.1f}; "
                f"ego {ego_location.x:.1f},{ego_location.y:.1f}); "
                "pick another --map/--seed or a shorter --distance")

    traffic_records: list[dict] = []
    traffic_actors: list[carla.Actor] = []
    if scenario.traffic_profile != "none" and scenario.traffic_count > 0:
        traffic_records = spawn_traffic(
            world, client, traffic_manager, scenario.traffic_count,
            scenario.traffic_profile, tm_port, seed=scenario.seed,
            min_distance_from=ego_point.location,
        )
        traffic_actors = [world.get_actor(record["actor_id"]) for record in traffic_records]
        traffic_actors = [actor for actor in traffic_actors if actor is not None]

    # Grip belongs to the weather, and the table must say which grip a stopping
    # distance was measured at. Applied after all vehicles exist (ego and NPCs)
    # and before the encounter starts.
    tire_friction = friction_for_weather(scenario.weather, scenario.tire_friction)
    friction_applied_to = apply_tire_friction(world, tire_friction)

    camera_bp = library.find("sensor.camera.rgb")
    camera_bp.set_attribute("image_size_x", str(WIDTH))
    camera_bp.set_attribute("image_size_y", str(HEIGHT))
    camera_bp.set_attribute("fov", str(FOV))
    camera = world.spawn_actor(camera_bp, CAMERA_TRANSFORM, attach_to=ego)

    frames: list[carla.Image] = []
    # stereo_cam: the primary camera is the left one; the right one sits
    # stereo_baseline_m along the vehicle's +y (right), same x, z and pitch.
    # Images are paired by arrival count, not by image.frame: measured on
    # 0.9.15 with the detector running, a camera labels two consecutive images
    # with the same frame number and skips the next (both cameras, ~1 tick in 3).
    right_camera = None
    seen: tuple[collections.deque, collections.deque] = (
        collections.deque(maxlen=8), collections.deque(maxlen=8))
    stereo = {"boxes": 0, "fallbacks": 0, "unpaired": 0, "label_mismatches": 0}
    if scenario.range_source == "stereo_cam":
        right_camera = world.spawn_actor(camera_bp, carla.Transform(
            carla.Location(x=CAMERA_TRANSFORM.location.x, y=scenario.stereo_baseline_m,
                           z=CAMERA_TRANSFORM.location.z),
            CAMERA_TRANSFORM.rotation), attach_to=ego)
        counts = itertools.count(), itertools.count()
        camera.listen(lambda image: (frames.clear(), frames.append(image),
                                     seen[0].append((next(counts[0]), image))))
        right_camera.listen(lambda image: seen[1].append((next(counts[1]), image)))
    else:
        camera.listen(lambda image: (frames.clear(), frames.append(image)))

    # The sensor counts events, but the count alone cannot say WHAT was hit.
    # A low-speed "collision" could be the pedestrian, scenery after passing it,
    # or another vehicle. Record enough to tell them apart.
    collisions = {"count": 0, "pedestrian": 0, "hardest_speed": 0.0}
    collision_events: list[dict] = []
    collision_bp = library.find("sensor.other.collision")
    collision_sensor = world.spawn_actor(collision_bp, carla.Transform(), attach_to=ego)

    def _on_collision(event) -> None:
        collisions["count"] += 1
        try:
            other = event.other_actor.type_id
            other_id = event.other_actor.id
        except RuntimeError:
            other = "unknown"
            other_id = None
        speed_at_hit = speed_of(ego)
        collisions["hardest_speed"] = max(collisions["hardest_speed"], speed_at_hit)
        if pedestrian is not None and other_id == pedestrian.id:
            collisions["pedestrian"] += 1
        impulse = event.normal_impulse
        collision_events.append({
            "frame": event.frame,
            "other_type_id": other,
            "other_actor_id": other_id,
            "is_pedestrian": bool(pedestrian is not None and other_id == pedestrian.id),
            "ego_speed_mps": round(speed_at_hit, 3),
            "impulse": round(math.sqrt(
                impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2), 3),
        })

    collision_sensor.listen(_on_collision)

    annotator = ProjectionAnnotator(world, WIDTH, HEIGHT, FOV, min_area=1.0)
    # The estimator needs the camera geometry: without the pitch the ground
    # plane is wrong (2.4/tan(19 deg) instead of 2.4/tan(34 deg) at 3.8 m), and
    # the stop lands 1.5 m too close while the log still says "4.1 m ahead".
    distance_estimator = MonocularDistance.from_fov(
        WIDTH, FOV,
        image_height_px=HEIGHT,
        camera_height_m=CAMERA_TRANSFORM.location.z,
        camera_pitch_deg=-CAMERA_TRANSFORM.rotation.pitch,
    )
    controller = BrakingController(
        distance_estimator,
        BrakingConfig(policy=scenario.policy, max_speed_mps=scenario.speed,
                      corridor_half_width_m=scenario.corridor_half_width_m,
                      corridor_prediction=scenario.corridor_prediction))

    model_detector = None
    if scenario.detector == "model":
        if not scenario.model:
            raise ValueError("--detector model requires --model")
        from perception.detector import Detector
        model_detector = Detector(
            scenario.model,
            device=scenario.detector_device,
            confidence=scenario.confidence,
            image_size=scenario.image_size,
            class_map=COCO_TO_PROJECT if scenario.coco_weights else None,
        )

    decision_logger = DecisionLogger(out_dir / "decisions.csv")

    for _ in range(10):
        # Keep the requested speed through the warm-up. Coasting with zero
        # throttle lost 0.9 m/s in half a second, so a run that was driven to
        # the target reached the encounter at 8.9 m/s and was then marked
        # "speed not reached" - the same class of defect as the old rest-start.
        if scenario.runup == "initial" and not scenario.ego_autopilot \
                and speed_of(ego) < scenario.speed:
            ego.apply_control(carla.VehicleControl(
                throttle=0.5, steer=steer_towards(world, ego)))
        world.tick()

    started = time.time()
    start_sim = world.get_snapshot().timestamp.elapsed_seconds
    forward = ego_point.get_forward_vector()
    right = ego_point.get_right_vector()

    min_gap = float("inf")
    min_bumper_gap = float("inf")
    min_ttc: float | None = None
    stopped_at: float | None = None
    stopped_bumper_gap: float | None = None
    stopped_time: float | None = None
    max_decel = 0.0
    max_speed = 0.0
    max_speed_before_brake = 0.0
    speed_samples: list[tuple[float, float]] = []
    min_lateral_gap = None
    speed_at_min_lateral = None
    speed_at_first_brake: float | None = None
    speed_at_first_detection: float | None = None
    hold_violations = 0
    pedestrian_was_in_corridor = False
    standing_ticks = 0
    standing_position = None
    previous_speed = 0.0
    previous_longitudinal: float | None = None
    previous_gap_time: float | None = None
    previous_position: carla.Location | None = None
    distance_m = 0.0
    moved = False
    braked = False
    first_detection_gap: float | None = None
    first_detection_time: float | None = None
    first_object_time: float | None = None
    first_brake_time: float | None = None
    first_decel_time: float | None = None
    first_detection_ttc: float | None = None
    first_brake_gap: float | None = None
    blind = False
    miss_started_at: float | None = None
    miss_start_gap: float | None = None
    delivered_frame_ms: float | None = None
    detections_total = 0
    recent_pedestrian: list[bool] = []
    recent_object: list[bool] = []
    first_object_gap: float | None = None
    first_object_gap_strict: float | None = None
    recent_object_strict: list[bool] = []
    first_object_match: dict | None = None
    last_frame = None
    stand_started_at: float | None = None
    stand_inside_at: float | None = None
    stand_position: carla.Location | None = None
    stand_drift = 0.0
    stand_cleared_at: float | None = None
    stand_resumed_at: float | None = None
    stepout_started_at: float | None = None
    stepout_start_gap: float | None = None
    stepout_start_lateral: float | None = None
    pending_commands: list[tuple[float, Command]] = []
    latency_s = scenario.latency_ms / 1000.0
    # Separate streams, so switching one error on does not move the other.
    range_rng = random.Random(f"{scenario.seed}:range")
    speed_rng = random.Random(f"{scenario.seed}:speed")
    tick = 0

    try:
        while True:
            world.tick()
            tick += 1
            sim_time = world.get_snapshot().timestamp.elapsed_seconds
            elapsed = sim_time - start_sim
            wall_time = time.time() - started
            speed = speed_of(ego)
            # `blind` is per-tick: the camera_silent condition re-arms it every
            # tick, while a detector_miss window must end when it expires.
            blind = False
            detected_image = None

            if not ego.is_alive:
                break

            if previous_position is not None:
                distance_m += previous_position.distance(ego.get_location())
            previous_position = ego.get_location()

            gap = None
            longitudinal = None
            lateral = None
            if pedestrian is not None:
                longitudinal, lateral = ego_frame_gap(ego, pedestrian)
                behaviour = scenario.pedestrian
                if behaviour == "stepout" and scenario.stepout_entry_ttc_s is not None:
                    if stepout_started_at is None and stepout_should_start(
                            longitudinal, lateral, speed,
                            scenario.corridor_half_width_m,
                            scenario.stepout_entry_ttc_s):
                        stepout_started_at = elapsed
                        stepout_start_gap = longitudinal
                        stepout_start_lateral = abs(lateral)
                    behaviour = ("occluded_walk" if stepout_started_at is not None
                                 else "standing")
                elif behaviour == "sudden_stand":
                    entry_ttc = (scenario.stepout_entry_ttc_s
                                 or SUDDEN_STAND_ENTRY_TTC_S)
                    if stand_started_at is None and stepout_should_start(
                            longitudinal, lateral, speed,
                            scenario.corridor_half_width_m, entry_ttc):
                        stand_started_at = elapsed
                    in_corridor = abs(lateral) <= scenario.corridor_half_width_m
                    if (stand_started_at is not None and in_corridor
                            and stand_inside_at is None):
                        stand_inside_at = elapsed
                        stand_position = pedestrian.get_location()
                    inside_s = (None if stand_inside_at is None
                                else elapsed - stand_inside_at)
                    behaviour = sudden_stand_behaviour(
                        stand_started_at is not None, in_corridor, inside_s,
                        scenario.stand_seconds)
                    if (behaviour == "standing" and stand_position is not None):
                        stand_drift = max(
                            stand_drift,
                            pedestrian.get_location().distance(stand_position))
                    if (stand_inside_at is not None and stand_cleared_at is None
                            and abs(lateral) > scenario.corridor_half_width_m + 0.5):
                        stand_cleared_at = elapsed
                    if (stand_cleared_at is not None and stand_resumed_at is None
                            and speed > 5.0):
                        stand_resumed_at = elapsed
                elif behaviour in ("occluded", "stepout"):
                    # Stands still until the ego is close enough, then steps out.
                    behaviour = occluded_behaviour(longitudinal,
                                                   scenario.trigger_distance_m)
                elif behaviour == "crossing" and longitudinal > scenario.trigger_distance_m:
                    # A walker that starts crossing at t=0 has left the lane
                    # before a 10 m/s ego arrives, so the run measured an empty
                    # road and "stopped" at a wall 40 m later. Wait for the ego.
                    behaviour = "standing"
                drive_pedestrian(pedestrian, behaviour, elapsed, forward, right,
                                 lateral)
                gap = ego.get_location().distance(pedestrian.get_location())
                min_gap = min(min_gap, gap)
                if longitudinal > 0.0:
                    # Only while the pedestrian is still ahead: after passing
                    # it the longitudinal gap goes negative and means nothing.
                    min_bumper_gap = min(min_bumper_gap, bumper_gap(longitudinal))

                if walker_in_corridor(lateral, longitudinal, scenario.corridor_half_width_m):
                    pedestrian_was_in_corridor = True

                # Lateral separation at the pass. A crossing pedestrian can be
                # cleared by a few tens of centimetres while the centre-to-centre
                # gap looks like metres; nothing else in the summary records it.
                if abs(longitudinal) <= 10.0:
                    if min_lateral_gap is None or abs(lateral) < min_lateral_gap:
                        min_lateral_gap = abs(lateral)
                        speed_at_min_lateral = speed

                # A pedestrian outside the driving corridor must not dominate
                # the TTC: passing a walker on the pavement is not a near miss.
                if (walker_in_corridor(lateral, longitudinal,
                                       scenario.corridor_half_width_m)
                        and previous_longitudinal is not None
                        and previous_gap_time is not None
                        and speed > 0.5):
                    dt = sim_time - previous_gap_time
                    if 0.0 < dt <= 1.0:
                        closing = (previous_longitudinal - longitudinal) / dt
                        if closing > 0.1:
                            ttc = longitudinal / closing
                            min_ttc = ttc if min_ttc is None else min(min_ttc, ttc)
                previous_longitudinal = longitudinal
                previous_gap_time = sim_time

            # Fault injection: the camera stops delivering frames.
            if scenario.fault == "camera_silent" and elapsed >= scenario.fault_at:
                blind = True
            if not blind:
                delivered_frame_ms = sim_time * 1000.0

            # Fault injection: the detector reports nothing for a window while
            # the camera keeps delivering frames. This is a perception failure,
            # not a sensor failure, so the frame still counts as delivered.
            if scenario.fault == "detector_miss":
                miss_started_at, miss_blind = miss_state(
                    elapsed, miss_started_at, scenario.miss_seconds,
                    longitudinal, scenario.fault_gap, scenario.fault_at)
                if miss_blind:
                    blind = True
                    if miss_start_gap is None and longitudinal is not None:
                        miss_start_gap = longitudinal

            if blind:
                boxes: list[Box] = []
            elif scenario.detector == "oracle":
                boxes2d = annotator.extract(camera=camera, ego_id=ego.id)
                boxes = [
                    Box(b.x_min, b.y_min, b.x_max, b.y_max, 1.0, b.class_id)
                    for b in boxes2d
                ]
                oracle_actor_ids = {box: b.actor_id for box, b in zip(boxes, boxes2d)}
            elif frames:
                detected_image = frames[-1]
                raw = np.frombuffer(detected_image.raw_data, dtype=np.uint8)
                frame = raw.reshape((HEIGHT, WIDTH, 4))[:, :, :3]
                last_frame = frame
                boxes = model_detector.detect(frame)
            else:
                boxes = []

            detections_total += len(boxes)
            # The detection that is the walker (same rule as the first-object
            # match below): the per-tick ranging log, and the model arm's truth.
            walker_box = walker_det = None
            if pedestrian is not None:
                walker_box = annotator.project_actor(pedestrian, camera)
                if walker_box is not None:
                    walker_det = next((box for box in boxes if detection_matches(
                        box, walker_box, classes=(0, 1, 4))), None)
            ranges: dict[Box, tuple[float, float]] = {}
            if scenario.range_source in ("truth", "stereo") and boxes:
                if scenario.detector == "oracle":
                    truth_actors = {box: world.get_actor(actor_id)
                                    for box, actor_id in oracle_actor_ids.items()}
                else:
                    truth_actors = {} if walker_det is None else {walker_det: pedestrian}
                for box, actor in truth_actors.items():
                    if actor is None:
                        continue
                    # shortcut: actor origin, not its nearest face; exact for a walker.
                    along, across = ego_frame_gap(ego, actor)
                    value = policy_range(
                        scenario.range_source, along - CAMERA_TRANSFORM.location.x,
                        across, scenario.stereo_baseline_m, range_rng)
                    if value is not None:
                        ranges[box] = value
            elif scenario.range_source == "stereo_cam" and boxes:
                # The image the detector saw: frames[-1] may have moved on since.
                left_image = (detected_image if detected_image is not None
                              else frames[-1] if frames else None)
                right_image = None
                for _ in range(40 if left_image is not None else 0):
                    # Up to 0.2 s for the right image with the same arrival count.
                    index = next((n for n, image in list(seen[0])
                                  if image is left_image), None)
                    right_image = next((image for n, image in list(seen[1])
                                        if index is not None and n == index), None)
                    if right_image is not None:
                        break
                    time.sleep(0.005)
                pair = None
                if right_image is not None:
                    pair = _gray(left_image), _gray(right_image)
                    stereo["label_mismatches"] += left_image.frame != right_image.frame
                elif left_image is not None:
                    stereo["unpaired"] += 1
                for box in boxes:
                    stereo["boxes"] += 1
                    disparity = None if pair is None else stereo_disparity(
                        *pair, box, scenario.stereo_baseline_m)
                    if disparity is None:
                        stereo["fallbacks"] += 1   # the policy keeps mono for it
                        continue
                    ranges[box] = stereo_range(
                        disparity, (box.y1 + box.y2) / 2.0, (box.x1 + box.x2) / 2.0,
                        scenario.stereo_baseline_m)
            # "The detector found the pedestrian" has to mean the pedestrian,
            # not any object. Taking the first non-empty frame set the range at
            # the spawn distance whenever a sign or a far car was detected, and
            # in fog it reported 59 m through a 12 m wall. Match the
            # pedestrian's own projection, and require two of the last three
            # frames so that one false positive cannot do it.
            if (pedestrian is not None and gap is not None
                    and (first_detection_gap is None or first_object_gap is None
                         or first_object_gap_strict is None)):
                ped_box = walker_box
                upright = ()
                class_correct = False
                strict = False
                matched = None
                if ped_box is not None:
                    # Any standing person is a cyclist or a motorcycle to this
                    # detector until it is close: only the class-correct range
                    # is a claim about pedestrian recognition, while the
                    # class-agnostic one is what a braking policy can act on.
                    upright = any(
                        detection_matches(box, ped_box, classes=(0, 1, 4))
                        for box in boxes)
                    class_correct = any(
                        detection_matches(box, ped_box, classes=(0,))
                        for box in boxes)
                    strict = any(
                        detection_matches_strict(box, ped_box, classes=(0, 1, 4))
                        for box in boxes)
                    matched = walker_det
                recent_object.append(upright)
                recent_object_strict.append(strict)
                del recent_object_strict[:-3]
                recent_pedestrian.append(class_correct)
                del recent_object[:-3]
                del recent_pedestrian[:-3]
                if (first_object_gap is None and len(recent_object) >= 3
                        and sum(recent_object) >= 2):
                    first_object_gap = gap
                    first_object_time = elapsed
                    if matched is not None and ped_box is not None:
                        # Kept so a confirmation can be checked by hand: the
                        # detection, and the pedestrian's projection it matched.
                        first_object_match = {
                            "detection": [round(matched.x1, 1), round(matched.y1, 1),
                                          round(matched.x2, 1), round(matched.y2, 1)],
                            "class_id": matched.class_id,
                            "confidence": round(matched.confidence, 3),
                            "pedestrian_box": [round(ped_box.x_min, 1), round(ped_box.y_min, 1),
                                               round(ped_box.x_max, 1), round(ped_box.y_max, 1)],
                        }
                        if scenario.save_first_object_frame and last_frame is not None:
                            save_match_frame(out_dir / "first_object.png", last_frame,
                                             matched, ped_box)
                if (first_object_gap_strict is None and len(recent_object_strict) >= 3
                        and sum(recent_object_strict) >= 2):
                    first_object_gap_strict = gap
                if (first_detection_gap is None and len(recent_pedestrian) >= 3
                        and sum(recent_pedestrian) >= 2):
                    first_detection_gap = gap
                    first_detection_time = elapsed
                    # TTC at the moment the detector confirms the pedestrian.
                    # This is the quantity the occlusion protocol measures: not
                    # when the pedestrian appears, but when it is seen.
                    # TTC0 is only defined while the ego is moving; dividing by
                    # max(speed, 0.1) turned a stopped car into 138 s.
                    first_detection_ttc = gap / speed if speed > 0.5 else None
                    speed_at_first_detection = speed

            raw_command = controller.update(
                detections=boxes,
                speed_mps=policy_speed(speed, scenario.speed_bias,
                                       scenario.speed_noise_mps, speed_rng),
                now_ms=sim_time * 1000.0,
                frame_time_ms=delivered_frame_ms,
                visibility_m=scenario.visibility_m,
                ranges=ranges,
            )
            decision_logger.log(
                raw_command, wall_time, sim_time, len(boxes),
                walker_est_m=(None if walker_det is None
                              else ranges[walker_det][0]
                              if scenario.range_source == "stereo_cam" and walker_det in ranges
                              else distance_estimator.estimate_detail(walker_det)[0]),
                walker_true_m=(None if walker_det is None
                               else longitudinal - CAMERA_TRANSFORM.location.x))
            pending_commands.append((sim_time, raw_command))
            command = delayed_command(pending_commands, sim_time, latency_s)

            if not braked:
                # Speed when the encounter began, not the speed reached later on
                # an empty road. Recorded before the brake test: a run whose
                # first control tick brakes would otherwise store 0.0 and be
                # marked "speed not reached".
                max_speed_before_brake = max(max_speed_before_brake, speed)
            if command is not None and command.brake > 0.1:
                braked = True
                if first_brake_gap is None and gap is not None:
                    first_brake_gap = gap
                    speed_at_first_brake = speed
                    first_brake_time = elapsed
            if (first_brake_time is not None and first_decel_time is None
                    and speed_at_first_brake is not None
                    and speed < speed_at_first_brake - 0.3):
                first_decel_time = elapsed

            decel = (previous_speed - speed) / DT
            max_decel = max(max_decel, decel)
            previous_speed = speed
            max_speed = max(max_speed, speed)
            speed_samples.append((sim_time, speed))

            if command is None:
                throttle = 0.0
                brake = 0.0
            elif command.state == "normal":
                target = command.target_speed_mps
                if target is None:
                    target = scenario.speed
                # Proportional throttle instead of bang-bang: holding the pedal
                # down and lifting it is what made the old runs lurch.
                throttle = 0.0 if speed >= target else min(
                    1.0, 0.2 + 0.5 * (target - speed))
                brake = 0.0
            else:
                throttle = command.throttle
                brake = command.brake

            if (scenario.fault == "brake_weak" and elapsed >= scenario.fault_at):
                brake *= scenario.brake_scale

            passed_and_stopped = (
                scenario.stop_after_pass and longitudinal is not None
                and longitudinal < 0.0 and speed < 0.1)
            if scenario.stop_after_pass and longitudinal is not None and longitudinal < 0.0:
                throttle, brake = 0.0, 1.0

            if command is None:
                ego.apply_control(carla.VehicleControl(
                    throttle=0.0, brake=0.0, steer=0.0))
            elif scenario.ego_autopilot:
                # AEB layer: brake when the policy says so, otherwise leave the
                # Traffic Manager in control. The desired speed is lowered too,
                # or the TM keeps throttling against the brake and the car
                # creeps to within 1.3 m of the pedestrian.
                desired = 0.0 if brake > 0.1 else (
                    command.target_speed_mps if command.target_speed_mps is not None
                    else scenario.speed)
                if brake > 0.1:
                    desired = 0.0
                try:
                    traffic_manager.set_desired_speed(ego, max(0.0, desired))
                except AttributeError:
                    pass
                if brake > 0.1:
                    ego.apply_control(carla.VehicleControl(
                        throttle=0.0, brake=brake, steer=0.0))
            else:
                steer = steer_towards(world, ego, lookahead_m=max(6.0, 0.8 * speed))
                ego.apply_control(carla.VehicleControl(
                    throttle=throttle, brake=brake, steer=steer))

            if passed_and_stopped:
                break

            if speed > 1.0:
                moved = True
            # A single tick under STANDSTILL_SPEED_MPS is brake-sensor noise while the car is
            # still rolling; require a quarter second before calling it stopped.
            standing_ticks = standing_ticks + 1 if (moved and speed < STANDSTILL_SPEED_MPS) else 0
            if standing_ticks >= 5 and stopped_at is None:
                stopped_at = gap
                stopped_time = sim_time
                standing_position = ego.get_location()
                if longitudinal is not None:
                    stopped_bumper_gap = bumper_gap(longitudinal)

            # After the standstill the car must stay there. Measured as motion,
            # not as a speed sample: a released brake shows up as displacement.
            if stopped_at is not None and standing_position is not None:
                if ego.get_location().distance(standing_position) > 0.3:
                    hold_violations += 1

            if (stopped_at is not None
                    and sim_time - stopped_time > scenario.hold_after_stop_s):
                break
            if elapsed > scenario.max_seconds:
                break

        config = controller.config
        speed_limit = scenario.speed
        if scenario.visibility_m is not None:
            speed_limit = min(speed_limit, speed_envelope(
                scenario.visibility_m - config.camera_to_bumper_m - config.standoff_m,
                config.comfort_decel_mps2, config.reaction_time_s))

        summary = {
            **asdict(scenario),
            "out_dir": str(out_dir),
            "ticks": tick,
            "sim_time_s": round(world.get_snapshot().timestamp.elapsed_seconds, 2),
            "wall_time_s": round(time.time() - started, 2),
            "distance_m": round(distance_m, 2),
            "min_gap_m": round(min_gap, 2) if math.isfinite(min_gap) else None,
            "min_bumper_gap_m": (round(min_bumper_gap, 2)
                                 if math.isfinite(min_bumper_gap) else None),
            "stopped_gap_m": None if stopped_at is None else round(stopped_at, 2),
            "stopped_bumper_gap_m": stopped_bumper_gap,
            "stopped": stopped_at is not None,
            "hold_violations": hold_violations,
            "pedestrian_was_in_corridor": pedestrian_was_in_corridor,
            "stand_started_at_s": stand_started_at,
            "stand_inside_at_s": stand_inside_at,
            "stand_inside_s": (round(min(elapsed - stand_inside_at,
                                         scenario.stand_seconds), 2)
                               if stand_inside_at is not None else None),
            "stand_drift_m": round(stand_drift, 2),
            "stand_cleared_at_s": stand_cleared_at,
            "stand_release_s": (round(stand_resumed_at - stand_cleared_at, 2)
                                if stand_resumed_at is not None
                                and stand_cleared_at is not None else None),
            "stepout_started_at_s": stepout_started_at,
            "stepout_start_gap_m": (round(stepout_start_gap, 2)
                                    if stepout_start_gap is not None else None),
            "stepout_start_lateral_m": (round(stepout_start_lateral, 2)
                                        if stepout_start_lateral is not None else None),
            "collisions": collisions["count"],
            "pedestrian_contacts": collisions["pedestrian"],
            "contact_speed_mps": round(collisions["hardest_speed"], 2),
            "first_contact_speed_mps": next(
                (round(event["ego_speed_mps"], 2) for event in collision_events
                 if event.get("is_pedestrian")), None),
            "max_decel_mps2": round(max_decel, 2),
            "max_decel_005s_mps2": round(max_decel_over_window(speed_samples, 0.5), 2),
            "min_lateral_gap_m": (round(min_lateral_gap, 2)
                                  if min_lateral_gap is not None else None),
            "min_lateral_clearance_m": (
                round(min_lateral_gap - scenario.ego_half_width_m - PED_RADIUS_M, 2)
                if min_lateral_gap is not None else None),
            "speed_at_min_lateral_mps": (round(speed_at_min_lateral, 2)
                                         if speed_at_min_lateral is not None else None),
            "max_speed_mps": round(max_speed, 2),
            "max_speed_before_brake_mps": round(max_speed_before_brake, 2),
            "tire_friction": tire_friction,
            "friction_applied_to": friction_applied_to,
            "speed_limit_mps": round(speed_limit, 2),
            "speed_reached": max_speed_before_brake >= 0.95 * max(speed_limit, 0.1),
            "min_ttc_s": None if min_ttc is None else round(min_ttc, 3),
            "near_miss": bool(min_ttc is not None and min_ttc <= 1.5),
            "braked": braked,
            "first_object_gap_m": (
                None if first_object_gap is None else round(first_object_gap, 2)),
            "first_object_gap_strict_m": (
                None if first_object_gap_strict is None
                else round(first_object_gap_strict, 2)),
            "first_object_match": first_object_match,
            "pedestrian_blueprint_id": walker_id,
            "pedestrian_is_child": walker_is_child,
            "first_detection_gap_m": (
                None if first_detection_gap is None else round(first_detection_gap, 2)),
            "first_detection_ttc_s": (
                None if first_detection_ttc is None else round(first_detection_ttc, 3)),
            "speed_at_first_detection_mps": (
                None if speed_at_first_detection is None
                else round(speed_at_first_detection, 2)),
            "first_brake_gap_m": (
                None if first_brake_gap is None else round(first_brake_gap, 2)),
            "first_object_time_s": (
                None if first_object_time is None else round(first_object_time, 3)),
            "object_to_brake_s": (
                None if first_object_time is None or first_brake_time is None
                else round(first_brake_time - first_object_time, 3)),
            "first_detection_time_s": (
                None if first_detection_time is None
                else round(first_detection_time, 3)),
            "first_brake_time_s": (
                None if first_brake_time is None else round(first_brake_time, 3)),
            "detection_to_brake_s": (
                None if first_detection_time is None or first_brake_time is None
                else round(first_brake_time - first_detection_time, 3)),
            "first_decel_time_s": (
                None if first_decel_time is None else round(first_decel_time, 3)),
            "brake_to_decel_s": (
                None if first_brake_time is None or first_decel_time is None
                else round(first_decel_time - first_brake_time, 3)),
            "speed_at_first_brake_mps": (
                None if speed_at_first_brake is None
                else round(speed_at_first_brake, 2)),
            "mean_detections": round(detections_total / max(tick, 1), 2),
            "false_stop": bool(
                scenario.obstacle == "none" and braked and moved),
            "miss": bool(
                scenario.obstacle == "pedestrian"
                and not braked
                and (collisions["count"] > 0 or (math.isfinite(min_gap) and min_gap < 2.0))),
            "blind_at_end": blind,
            "miss_seconds": (scenario.miss_seconds
                             if scenario.fault == "detector_miss" else None),
            "miss_start_time_s": (None if miss_started_at is None
                                  else round(miss_started_at, 2)),
            "miss_start_gap_m": (None if miss_start_gap is None
                                 else round(miss_start_gap, 1)),
            "traffic": traffic_records,
            **({"stereo_boxes": stereo["boxes"],
                "stereo_fallbacks": stereo["fallbacks"],
                "stereo_fallback_share": (round(stereo["fallbacks"] / stereo["boxes"], 4)
                                          if stereo["boxes"] else None),
                # ticks without a right image of the same arrival count, and
                # pairs whose image.frame labels disagree (diagnostic only)
                "stereo_unpaired": stereo["unpaired"],
                "stereo_label_mismatches": stereo["label_mismatches"]}
               if scenario.range_source == "stereo_cam" else {}),
        }
        summary["outcome"] = classify(summary)
        # Summary first: a completed run must keep its result even if the
        # collision log fails. Writing the log first lost the run instead.
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        try:
            write_collisions(out_dir / "collisions.csv", collision_events)
        except Exception as error:  # noqa: BLE001
            summary["collision_log_error"] = f"{type(error).__name__}: {error}"
            summary_path.write_text(json.dumps(summary, indent=2))
    finally:
        decision_logger.close()
        camera.stop()
        camera.destroy()
        if right_camera is not None:
            right_camera.stop()
            right_camera.destroy()
        collision_sensor.stop()
        collision_sensor.destroy()
        for actor in traffic_actors:
            try:
                actor.destroy()
            except Exception:  # noqa: BLE001
                pass
        if pedestrian is not None:
            try:
                pedestrian.destroy()
            except Exception:  # noqa: BLE001
                pass
        if occluder is not None:
            try:
                occluder.destroy()
            except Exception:  # noqa: BLE001
                pass
        try:
            ego.destroy()
        except Exception:  # noqa: BLE001
            pass

    return summary


def write_collisions(path: Path, events: list[dict]) -> None:
    """Writes one row per contact event. Empty file when there were none.

    The field list is the union of the fixed columns and whatever keys the
    callback stored. It used to be a frozen four-name list while the callback
    emitted six, so the first contact raised ``ValueError`` after the summary
    had been written — every run that hit something lost its collision log.
    """
    fixed = ["frame", "other_type_id", "other_actor_id", "is_pedestrian",
             "ego_speed_mps", "impulse"]
    extra = sorted({key for event in events for key in event} - set(fixed))
    fields = fixed + extra
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        for event in events:
            writer.writerow(event)


def classify(summary: dict) -> str:
    """One label per run, so a batch can be counted without reading prose."""
    if summary["collisions"] > 0:
        return "collision"
    if summary["obstacle"] == "none":
        return "false_stop" if summary["false_stop"] else "clear"
    if summary["miss"]:
        return "miss"
    if summary["stopped"]:
        return "stopped"
    return "timeout"


def main(argv: list[str] | None = None) -> int:
    scenario = parse_args(argv)
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    summary = run_scenario(client, scenario)
    print(json.dumps(summary, indent=2))
    print(f"output: {summary['out_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
