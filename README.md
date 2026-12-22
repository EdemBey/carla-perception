# carla-perception

**A CARLA 0.9.15 pipeline that turns one camera image into a braking decision** — synthetic data
collection and labelling, YOLO26 detection, monocular distance, a braking policy, and closed-loop
tests that put it all in front of a pedestrian.

```
CARLA world -> RGB camera -> YOLO detector -> monocular distance -> braking policy -> vehicle control
```

[![tests](https://github.com/EdemBey/carla-perception/actions/workflows/ci.yml/badge.svg)](https://github.com/EdemBey/carla-perception/actions/workflows/ci.yml)

![Stopping distance: reaction plus braking, dry vs wet road](docs/braking_explainer.gif)

*The question the closed-loop results answer: is the pedestrian seen far enough ahead to stop?
(Illustration of the textbook stopping-distance formula, not a measurement.)*

| Clear | Dense fog |
| :---: | :---: |
| ![Simulated street, clear weather](docs/sim_clear.jpg) | ![Same kind of street in dense fog](docs/sim_fog.jpg) |

---

## Results

All numbers come from the project report. Detector: YOLO26s. `pool_v7` is trained on the old,
defective CARLA labels (parked vehicles and many people unlabelled), `pool_v8` on the fixed labels, `bdd_mix` adds real BDD100K frames.

**1. Fixing the labels lifted rendered-image accuracy.** Common test set, 6,000 rendered frames
that neither model saw, 640 px. Most of the gain is in vehicles; pedestrians and fog gain little:

| | Images | mAP50 `pool_v7` | mAP50 `pool_v8` |
| --- | ---: | ---: | ---: |
| All weathers | 6,000 | 0.498 | **0.724** |
| HardRain | 796 | 0.485 | 0.741 |
| DenseFog | 1,163 | 0.387 | 0.445 |

**2. Closed loop: the car stops.** Pedestrian standing in the lane, 3–10 m/s, ClearNoon / HardRain
/ DenseFog (in fog the 8 and 10 m/s cells are capped to 5.7 m/s), `pool_v7` at 640 px, 20–24 valid runs per cell: the median stopping gap is
**4.3–5.0 m in every cell**, the closest single stop 3.51 m, and **no run touched the pedestrian**.

**3. Simulation is not reality.** Zero-shot on real fog, night, rain and snow (ACDC, AP50,
1280 px):

| Model | Fog | Night | Rain | Snow |
| --- | ---: | ---: | ---: | ---: |
| COCO YOLO26s, no fine-tuning | 0.708 | **0.388** | 0.466 | 0.645 |
| `pool_v8`, CARLA only | 0.223 | 0.038 | 0.096 | 0.209 |
| `bdd_mix`, 61% real BDD | **0.757** | 0.373 | **0.488** | **0.670** |

A detector trained only on rendered frames loses most of its accuracy on real images.

**4. …and adding real data has a price in the simulator.** Same recipe, three shares of real
frames, 1280 px:

| Real share | Rendered mAP50 | Median first-detection distance, HardRain 50 km/h | Contacts | BDD AP50 | ACDC fog AP50 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **0.724** | **22.8 m** | **0/20** | 0.104 | 0.223 |
| 30% | 0.706 | 18.4 m | 1/20 | 0.540 | **0.764** |
| 61% | 0.689 | 14.6 m | 3/20 | **0.587** | 0.757 |

**5. The occlusion test: the camera saw it, the planner threw it away.** A pedestrian steps out
from behind a parked van at 30 km/h (Town03, `pool_v8`, 1280 px). *Trigger* is how far away the
car is when the pedestrian starts walking:

| Trigger | Van: detected at | Van: contacts | No van: detected at | No van: contacts |
| ---: | ---: | ---: | ---: | ---: |
| 15.6 m | 9.4 m | 10/11 | 30.5 m | 3/3 |
| 17.2 m | 10.1 m | 10/11 | 30.5 m | 3/3 |
| 18.9 m | 11.1 m | 10/11 | 30.5 m | 3/3 |
| 20.6 m | 12.4 m | 4/11 | 30.5 m | 0/3 |
| 22.2 m | 13.2 m | 0/11 | 30.5 m | 0/3 |

Each van cell includes one run that ends in a collision with the van itself, not the pedestrian.

Without the van the pedestrian is detected **17–21 m earlier — and is still hit at the short
triggers**. The brake logs show why: braking starts a median of 4–8 m from the pedestrian in both arms, because
the braking rule ignores anything more than 1.4 m from the lane axis until it walks in. The van
removes warning the planner would have discarded anyway. Only at the 20.6 m trigger may the van
matter, and three control runs cannot resolve that (Fisher exact p = 0.51).

---

## Why this exists

Training a detector on synthetic data is easy to start and hard to trust. Before asking *how good
is the model*, you have to know what is actually in the dataset: which classes, in what balance, how
many frames contain nothing at all, and how the labels were produced.

That is the layer this repository covers. It is deliberately boring work, and it is where most
synthetic-data projects quietly go wrong.

## Data pipeline

```
CARLA server ──► WorldManager        maps, weather presets, NPC traffic, ego vehicle
                     │
                     ▼
                 SensorManager       RGB camera, instance segmentation, depth, LiDAR
                     │
                     ▼
              AnnotationExtractor    actor id (G<<8 | B) → class → tight pixel bbox
                     │
                     ▼
                DatasetWriter        YOLO txt labels, train/val split, image export
                     │
                     ├──► Analytics         class balance, split sizes, empty frames
                     │
                     └──► train.py          YOLO26 training (optional)
                          verify_dataset.py  draw labels back onto frames
```

## What the first dataset audit found

The first 4,000-frame collection across Town01/02/04/05 and 11 weather presets produced:

| | |
| --- | ---: |
| Total frames | 4,000 |
| Train / validation | 3,200 / 800 |
| **Frames with no labelled object** | **2,249 (56%)** |
| Total objects | 2,468 |

Class balance across the labelled objects: **vehicle 73.8%**, **traffic light 20.0%**,
**stop sign 6.2%**.

![Dataset analytics dashboard](docs/dataset_analytics.png)

Two things follow from this, and they are the reason the dashboard exists:

1. **More than half the dataset was empty.** An empty frame is not a neutral sample — it teaches the
   detector that "nothing here" is a common answer, and it makes any aggregate metric look better
   than the model's behaviour on the frames that matter.
2. **One class dominated.** With 74% of objects being vehicles, a model can score well while being
   useless on everything else.

Pedestrians are absent because that run had `npc_pedestrians: 0`. Later collections added them;
the label fix behind `pool_v8` came out of a later audit that cross-checked the labels with a COCO
detector.

## Repository layout

```
carla_utils/
  world_manager.py        maps, weather, NPC spawning, ego vehicle
  sensor_manager.py       camera / depth / LiDAR attachment and tick handling
  annotation_extractor.py instance-segmentation masks → class ids → pixel bboxes
  dataset_writer.py       YOLO txt export, train/val split, image encoding
  analytics.py            dataset dashboard (class balance, split, empty frames)
  telemetry.py            per-frame ego and object kinematics next to the images
perception/
  detector.py             YOLO backends (.pt, .onnx, .engine)
  distance.py             monocular distance from box height (pinhole model)
  calibration.py          camera intrinsics from checkerboard images
control/
  braking.py              braking policy: corridor gate, speed envelope, hold
  log.py                  decision log
scripts/
  collect_dataset.py      main collection loop
  train.py                YOLO26 training on the collected set
  closed_loop.py          ego vs pedestrian: standing, crossing, step-out, occluded, ...
  route_drive.py          route driving with traffic lights and crossing walkers
  evaluate_*.py           KITTI, BDD100K, nuScenes, JAAD, ACDC, FACET and other evaluations
  check_leakage.py        train/test leakage check
  verify_dataset.py       draw labels onto frames for visual inspection
  generate_yolo_labels.py regenerate labels from a saved instance-mask set
  run_simulation.py       run the simulation without collecting
  spawn_traffic.py        traffic-only smoke test
  camera_view.py          single-camera viewer for debugging
config/
  carla_config.yaml       server, collection, camera, annotation, output
  train_config.yaml       model, hyperparameters, augmentation
tests/                    unit tests, no running simulator needed
docs/                     README figures
```

The collected dataset is **not** in this repository — regenerate it with `collect_dataset.py`.

## Quickstart

Tested against **CARLA 0.9.15**, Python 3.10 (the last version the client wheel supports).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install carla==0.9.15   # Linux/Windows wheel; on other systems use the one in the CARLA release
```

Start a server, then:

```bash
python scripts/collect_dataset.py --config config/carla_config.yaml
python scripts/verify_dataset.py --dataset dataset --split train --limit 20
python scripts/train.py --config config/train_config.yaml
```

Everything is driven from the two YAML files. `carla_config.yaml` sets the maps, the weather
presets, how many NPCs to spawn, the camera geometry and the annotation thresholds.

## Running CARLA headless on a cluster

CARLA needs a GPU and an X-less display. On a Slurm cluster the simulator runs inside Apptainer
while the Python client stays in a normal virtualenv:

```bash
# once: build the image and a writable overlay
apptainer build carla.sif docker://carlasim/carla:0.9.15
apptainer overlay create --size 25000 --sparse "$OVERLAY"

# server (on a GPU node)
apptainer exec --nv --overlay "$OVERLAY" \
  --env NVIDIA_VISIBLE_DEVICES=0 \
  --env NVIDIA_DRIVER_CAPABILITIES=all,graphics,utility,compute \
  carla.sif bash /home/carla/CarlaUE4.sh -RenderOffScreen -nosound -opengl

# client (elsewhere)
python verify_server.py
```

## Annotation schema

| id | class | CARLA actor prefix |
| ---: | --- | --- |
| 0 | pedestrian | `walker.pedestrian.*` |
| 1 | vehicle | `vehicle.*` |
| 2 | obstacle | `static.prop.*` matching cone / barrier / trashcan / container / box |
| 3 | traffic_light | `traffic.traffic_light*` |
| 4 | stop_sign | `traffic.stop*` |

Boxes come from the instance-segmentation buffer, not from projected 3D bounds: the actor id is
packed into the green and blue channels (`id = G<<8 | B`), so the label is the tight extent of the
pixels that actor actually occupies. Objects smaller than `min_bbox_area` are dropped, and a
projected-area check rejects actors that are almost fully occluded.

## Tests

```bash
pip install carla==0.9.15 pytest opencv-python-headless torch
python -m pytest -q tests/
```

317 tests: annotation maths, the braking policy, closed-loop bookkeeping, distance estimation,
dataset views, leakage checks. They use the CARLA client library's geometry types but never a
running simulator. CI also byte-compiles every script, which catches syntax errors in the files
that need a live simulator.

## Limitations

- **Sim-to-real gap.** CARLA-only detectors score 0.04–0.26 AP50 on real ACDC images; real data
  closes the gap but costs range in the simulator (table 4).
- **The planner's 1.4 m corridor**, not missed detections, decides most occlusion cells; a
  pedestrian standing at the kerb is ignored until it steps in. At the boundary the camera's range
  bias also mattered: with the true range in its place, contact became the usual outcome.
- **Small samples.** Occlusion cells have 11 van runs and 3 control runs, with correlated seeds; repeats move by a run or
  two.
- **No hardware.** No on-device latency and no real brake calibration; the closed loop exists only
  in the simulator.
- **No car-following.** The route test covers traffic lights and lane keeping, not traffic.

## My part

The pipeline code in this repository — collection, annotation, export and the dataset audit — is
mine. The project as a whole is a six-person interdisciplinary effort (computer science,
philosophy, public health); the written report and the section on accountability and acceptable
risk were joint work.

## Licence

MIT.
