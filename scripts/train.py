"""
train.py - YOLO26 training on the collected dataset.

Runs on the project server. CARLA renders on the fastest card (GPU 0, the
RTX 5070 Ti), so training takes the fastest card that is *free*: when no
collection is running that is GPU 0, and while CARLA is up it is GPU 1, the
RTX 2080 Ti. See carla_utils/gpu.py and AGENTS.md.

    .venv/bin/python scripts/train.py \
        --dataset runs/<user>/views/train-visible/dataset.yaml \
        --epochs 100 --name v6_yolo26s

    # force a card instead of auto-selecting
    .venv/bin/python scripts/train.py --dataset <yaml> --device cuda:1

A long run is resumable: if the session is interrupted, re-issue the same
command with --resume and training continues from weights/last.pt.

Optionally:
    .venv/bin/python scripts/train.py --config config/train_config.yaml
    .venv/bin/python scripts/train.py --dataset <yaml> --epochs 50 --batch 8
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from carla_utils.gpu import pick_gpu, query_gpus  # noqa: E402
from carla_utils.paths import run_root  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def detect_device() -> str:
    """Automatically selects the best available device.

    CUDA is checked before MPS. The result always carries an explicit index:
    a bare "cuda" resolves to device 0, which CARLA renders on.
    """
    gpus = query_gpus()
    if gpus:
        choice = pick_gpu(gpus)
        logger.info("🟢 CUDA available, training on %s", choice.describe())
        for gpu in gpus:
            if gpu.index != choice.index:
                logger.info("   leaving %s alone", gpu.describe())
        return f"cuda:{choice.index}"
    if torch.backends.mps.is_available():
        logger.info("🍎 Apple MPS (Metal) available")
        return "mps"
    logger.warning("⚠️  GPU not found - using CPU (training will be slower)")
    return "cpu"


def project_dir() -> Path:
    """Absolute per-user training root.

    It must be absolute: ultralytics resolves a relative `project` against its
    own runs_dir plus the task name, which silently writes to
    ``runs/detect/runs/<user>/...`` in the shared root.
    """
    return (Path.cwd() / run_root() / "train").resolve()


def train(cfg: dict, dataset_yaml: str, device: str | None,
          name: str | None = None, batch: int | None = None,
          resume: bool = False) -> None:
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
    out_cfg = dict(cfg["output"])
    # Every person trains into their own folder, never into a shared one.
    # The path must be ABSOLUTE: ultralytics resolves a relative `project`
    # against its own runs_dir plus the task name, which silently writes to
    # runs/detect/runs/<user>/... in the shared root.
    out_cfg["project"] = str(project_dir())
    if name:
        out_cfg["name"] = name
    if batch is not None:
        train_cfg["batch"] = batch

    # Determine device
    if device is None:
        device = train_cfg.get("device", "auto")
    # A bare "cuda" resolves to device 0, which CARLA renders on, so route it
    # through the same free-GPU search instead of letting torch pick GPU 0.
    if str(device).lower() in ("auto", "cuda"):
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
    logger.info("Seed:      %d", int(train_cfg.get("seed", 0)))
    logger.info("=" * 55)

    # Load the starting checkpoint: a fresh pretrained model, or the last
    # checkpoint of an interrupted run.
    if resume:
        last_checkpoint = Path(out_cfg["project"]) / out_cfg["name"] / "weights" / "last.pt"
        if not last_checkpoint.exists():
            raise FileNotFoundError(
                f"--resume requested but {last_checkpoint} does not exist; "
                "start a new run without --resume instead"
            )
        logger.info("Resuming from %s", last_checkpoint)
        model = YOLO(str(last_checkpoint))
    else:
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

        seed=int(train_cfg.get("seed", 0)),
        deterministic=True,
        pretrained=model_cfg.get("pretrained", True),
        resume=resume,
        verbose=True,
    )

    logger.info("\n✅ Training completed!")
    logger.info("Results saved to: %s/%s", out_cfg["project"], out_cfg["name"])

    # Validation
    logger.info("\n📊 Starting validation...")
    val_results = model.val(project=out_cfg["project"],
                            name=f"{out_cfg['name']}_val")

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
                        help="cuda:N, or auto for the fastest free GPU")
    parser.add_argument("--name", type=str, default=None,
                        help="Run name, overrides output.name")
    parser.add_argument("--batch", type=int, default=None,
                        help="Batch size, overrides training.batch")
    parser.add_argument("--seed", type=int, default=None,
                        help="Training seed, overrides training.seed")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Input size, overrides training.imgsz")
    parser.add_argument("--model", type=str, default=None,
                        help="Checkpoint name, overrides model.name")
    parser.add_argument("--lr0", type=float, default=None,
                        help="Initial learning rate, overrides hyperparameters.lr0; "
                             "use a small value when fine-tuning an existing checkpoint")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Resume from <project>/<name>/weights/last.pt")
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
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.imgsz is not None:
        cfg["training"]["imgsz"] = args.imgsz
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.lr0 is not None:
        cfg["hyperparameters"]["lr0"] = args.lr0

    train(cfg, dataset_yaml, args.device,
          name=args.name, batch=args.batch, resume=args.resume)


if __name__ == "__main__":
    main()
