"""
train.py - YOLO26 training on the collected dataset.

Runs NATIVELY on M5 (not in Docker):
    source .venv-train/bin/activate
    python scripts/train.py

Optionally:
    python scripts/train.py --config config/train_config.yaml
    python scripts/train.py --dataset dataset/dataset.yaml --epochs 50
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def detect_device() -> str:
    """Automatically selects the best available device."""
    if torch.backends.mps.is_available():
        logger.info("🍎 Apple MPS (Metal) available - using M5 GPU")
        return "mps"
    elif torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("🟢 CUDA available: %s", gpu_name)
        return "cuda"
    else:
        logger.warning("⚠️  GPU not found - using CPU (training will be slower)")
        return "cpu"


def train(cfg: dict, dataset_yaml: str, device: str | None) -> None:
    """Starts YOLO26 training."""
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("Ultralytics is not installed. Run: pip install ultralytics")
        sys.exit(1)

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    hyp = cfg["hyperparameters"]
    aug = cfg["augmentation"]
    out_cfg = cfg["output"]

    # Determine device
    if device is None:
        device = train_cfg.get("device", "auto")
        if device == "auto" or device == "mps":
            device = detect_device()

    logger.info("=" * 55)
    logger.info("🚀 Starting YOLO26 training")
    logger.info("=" * 55)
    logger.info("Model:     %s", model_cfg["name"])
    logger.info("Dataset:   %s", dataset_yaml)
    logger.info("Epochs:    %d", train_cfg["epochs"])
    logger.info("Batch:     %d", train_cfg["batch"])
    logger.info("Size:      %d", train_cfg["imgsz"])
    logger.info("Device:    %s", device)
    logger.info("=" * 55)

    # Load pretrained model
    model = YOLO(model_cfg["name"])

    # Start training
    results = model.train(
        data=dataset_yaml,
        epochs=train_cfg["epochs"],
        batch=train_cfg["batch"],
        imgsz=train_cfg["imgsz"],
        device=device,
        workers=train_cfg.get("workers", 4),
        patience=train_cfg.get("patience", 20),
        save_period=train_cfg.get("save_period", 10),

        # Hyperparameters
        lr0=hyp["lr0"],
        lrf=hyp["lrf"],
        momentum=hyp["momentum"],
        weight_decay=hyp["weight_decay"],
        warmup_epochs=hyp["warmup_epochs"],
        box=hyp["box"],
        cls=hyp["cls"],
        dfl=hyp["dfl"],

        # Augmentations
        hsv_h=aug["hsv_h"],
        hsv_s=aug["hsv_s"],
        hsv_v=aug["hsv_v"],
        degrees=aug["degrees"],
        translate=aug["translate"],
        scale=aug["scale"],
        flipud=aug["flipud"],
        fliplr=aug["fliplr"],
        mosaic=aug["mosaic"],
        mixup=aug["mixup"],

        # Output
        project=out_cfg["project"],
        name=out_cfg["name"],
        exist_ok=out_cfg.get("exist_ok", False),

        pretrained=model_cfg.get("pretrained", True),
        verbose=True,
    )

    logger.info("\n✅ Training completed!")
    logger.info("Results saved to: %s/%s", out_cfg["project"], out_cfg["name"])

    # Validation
    logger.info("\n📊 Starting validation...")
    val_results = model.val()

    # Final metrics
    logger.info("\n" + "=" * 55)
    logger.info("🎯 Final metrics")
    logger.info("=" * 55)
    try:
        metrics = val_results.results_dict
        logger.info("mAP@0.5:      %.4f", metrics.get("metrics/mAP50(B)", 0))
        logger.info("mAP@0.5:0.95: %.4f", metrics.get("metrics/mAP50-95(B)", 0))
        logger.info("Precision:    %.4f", metrics.get("metrics/precision(B)", 0))
        logger.info("Recall:       %.4f", metrics.get("metrics/recall(B)", 0))
    except Exception:
        logger.info("Metrics: see folder %s/%s", out_cfg["project"], out_cfg["name"])
    logger.info("=" * 55)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO26 training on CARLA dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="config/train_config.yaml",
                        help="Path to training config")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Path to dataset.yaml (overrides config)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of epochs (overrides config)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: mps / cuda / cpu (auto if not specified)")
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config not found: %s", config_path)
        sys.exit(1)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # CLI override
    dataset_yaml = args.dataset or "dataset/dataset.yaml"
    if not Path(dataset_yaml).exists():
        logger.error("dataset.yaml not found: %s", dataset_yaml)
        sys.exit(1)

    if args.epochs:
        cfg["training"]["epochs"] = args.epochs

    train(cfg, dataset_yaml, args.device)


if __name__ == "__main__":
    main()
