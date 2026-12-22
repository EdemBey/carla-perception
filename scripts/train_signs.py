#!/usr/bin/env python
"""Train the traffic-sign/light detector. Standalone: no carla, no project paths.

Runs unchanged on the SDU UCloud B200 job or on i42:

    python train_signs.py --data /work/Carla/data/signs_dataset/dataset.yaml \
        --model yolo26s.pt --epochs 60 --imgsz 1280 --batch 16 --name signs_1280
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sign/light detector")
    parser.add_argument("--data", required=True, help="dataset.yaml")
    parser.add_argument("--model", default="yolo26s.pt",
                        help="starting checkpoint (COCO weights or a .pt path)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="signs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        workers=args.workers,
        patience=args.patience,
        cache=False,
        pretrained=True,
        plots=True,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
