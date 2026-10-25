# carla-perception

**A data-collection and annotation pipeline for a CARLA-based perception study** — world and
weather management, sensor capture, instance-segmentation masks to YOLO labels, and an audit of
what actually ended up in the dataset.

[![tests](https://github.com/EdemBey/carla-perception/actions/workflows/ci.yml/badge.svg)](https://github.com/EdemBey/carla-perception/actions/workflows/ci.yml)

> **Status: in progress.** This repository is the data pipeline, not a benchmark. No model
> performance numbers are claimed here — the benchmark run has not happened yet.

---

## Why this exists

Training a detector on synthetic data is easy to start and hard to trust. Before asking *how good
is the model*, you have to know what is actually in the dataset: which classes, in what balance, how
many frames contain nothing at all, and how the labels were produced.

That is the layer this repository covers. It is deliberately boring work, and it is where most
synthetic-data projects quietly go wrong.

## Pipeline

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

## What the audit found

A 4,000-frame collection across Town01/02/04/05 and 11 weather presets produced:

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

Pedestrians are absent because that run had `npc_pedestrians: 0`. The annotation schema supports
them (class 0); the collection config has to ask for them.

## Repository layout

```
carla_utils/
  world_manager.py        maps, weather, NPC spawning, ego vehicle
  sensor_manager.py       camera / depth / LiDAR attachment and tick handling
  annotation_extractor.py instance-segmentation masks → class ids → pixel bboxes
  dataset_writer.py       YOLO txt export, train/val split, image encoding
  analytics.py            dataset dashboard (class balance, split, empty frames)
scripts/
  collect_dataset.py      main collection loop
  train.py                YOLO26 training on the collected set
  verify_dataset.py       draw labels onto frames for visual inspection
  generate_yolo_labels.py regenerate labels from a saved instance-mask set
  run_simulation.py       run the simulation without collecting
  spawn_traffic.py        traffic-only smoke test
  camera_view.py          single-camera viewer for debugging
config/
  carla_config.yaml       server, collection, camera, annotation, output
  train_config.yaml       model, hyperparameters, augmentation
tests/                    annotation maths (runs without CARLA)
docs/                     dataset dashboard
```

The collected dataset is **not** in this repository — regenerate it with `collect_dataset.py`.

## Quickstart

Tested against **CARLA 0.9.15/0.9.16**, Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# the `carla` client ships with the simulator release, not with pip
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
python -m unittest discover -s tests -t . -v
```

The suite covers the annotation maths — id decoding from the two colour bytes, class mapping,
YOLO normalisation, ego-vehicle exclusion, area filtering — with a stubbed `carla` module, so it
runs on a plain CI runner. CI also byte-compiles every script, which catches syntax errors in the
files that need a live simulator.

What is *not* covered by tests: anything that touches a running simulator.

## Limitations and next steps

- The current collection has no pedestrians; the config needs `npc_pedestrians > 0` and a re-run.
- Labels are derived from visible pixels, so a fully occluded actor produces no label rather than
  an occluded one — the detector will learn to ignore what it cannot see.
- One camera, fixed 90° FOV, fixed 1280×720. No multi-view or distance-stratified sampling yet.
- The empty-frame rate needs a collection-side fix (skip frames with no labels, or deliberately
  keep a fixed small fraction as negatives) instead of being filtered after the fact.
- Weather-preset breakdown of recall is the next thing to measure, once the benchmark run exists.

## My part

The pipeline code in this repository — collection, annotation, export and the dataset audit — is
mine. The project as a whole is a six-person interdisciplinary effort (computer science,
philosophy, public health); the written report and the section on accountability and acceptable
risk were joint work.

## Licence

MIT.
