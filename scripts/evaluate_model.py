#!/usr/bin/env python
"""evaluate_model.py - one script, one file, every number the report needs.

Why this exists
---------------
The report once carried mAP figures that nobody had measured, copied by hand
into a LaTeX table. Hand-copying numbers is how that happens. This script runs
the evaluation and writes metrics.json plus report.md; every figure that reaches
the report must be traceable to that file.

Three kinds of view, three different validities
-----------------------------------------------
  overall      train-visible, whose val side is the untouched physical ground
               truth. mAP is valid. This is the headline number.
  per weather  weather_<Preset>: filtering is per FRAME, so every box in a kept
               frame is kept. mAP is valid.
  per band     band_0_12 / band_12_25 / band_25_plus: filtering is per BOX, so a
               correct detection of an out-of-band object scores as a false
               positive. mAP is NOT defined. RECALL ONLY.

The band rows are stripped of mAP and precision on purpose, in both the JSON and
the markdown. Do not "restore" them.

Usage:
    .venv/bin/python scripts/evaluate_model.py \
        --model runs/<user>/train/<name>/weights/best.pt

It evaluates on the fastest free GPU (see carla_utils/gpu.py); pass
``--device cuda:N`` to pin a card.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.gpu import pick_gpu, query_gpus  # noqa: E402
from carla_utils.paths import run_dir  # noqa: E402

METRIC_KEYS = {
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
}
# The five project classes, in the fixed order. Children are merged into
# pedestrians, so there is no separate child class.
CLASS_NAMES = {
    0: "pedestrian",
    1: "cyclist",
    2: "car",
    3: "truck",
    4: "motorcycle",
}
BAND_NOTE = "mAP is not defined on a band view"
KIND_OVERALL = "overall"
KIND_WEATHER = "weather"
KIND_WEATHER_VISIBLE = "weather_visible"
KIND_BAND = "band"
KIND_OOD = "ood"


def count_val_assets(view: Path) -> tuple[int, int]:
    """Returns (images, ground-truth instances) for the val side of a view."""
    images = len(list((view / "images" / "val").glob("*.jpg")))
    instances = 0
    for label in (view / "labels" / "val").glob("*.txt"):
        try:
            text = label.read_text()
        except OSError:
            continue
        instances += len([line for line in text.splitlines() if line.strip()])
    return images, instances


def sanitize_row(row: dict) -> dict:
    """Removes metrics that are not defined for the row's view kind."""
    if row["kind"] == KIND_BAND:
        row = dict(row)
        row["map50"] = None
        row["map50_95"] = None
        row["precision"] = None
        row["per_class"] = []
        row["note"] = BAND_NOTE
    return row


def build_markdown(rows: list[dict], missing: list[str]) -> str:
    lines = ["# Detector evaluation", ""]
    if missing:
        lines.append("Views that were missing and therefore not evaluated:")
        for name in missing:
            lines.append(f"- `{name}`")
        lines.append("")

    lines.append("## Overall (unfiltered physical ground truth)")
    lines.append("")
    lines.append("| view | images | GT instances | mAP50 | mAP50-95 | precision | recall |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        if row["kind"] != KIND_OVERALL:
            continue
        lines.append(_row_line(row))

    lines.append("")
    lines.append("## Per class (overall view, unfiltered physical ground truth)")
    lines.append("")
    lines.append("| class | mAP50 | mAP50-95 | recall |")
    lines.append("|---|---|---|---|")
    for row in rows:
        if row["kind"] != KIND_OVERALL:
            continue
        for entry in row.get("per_class") or []:
            lines.append(_row_line(entry, columns=("class", "map50", "map50_95", "recall")))

    lines.append("")
    lines.append("## Per weather preset (frame-filtered, mAP valid)")
    lines.append("")
    lines.append("| view | images | GT instances | mAP50 | mAP50-95 | recall |")
    lines.append("|---|---|---|---|---|---|")
    for row in rows:
        if row["kind"] != KIND_WEATHER:
            continue
        lines.append(_row_line(row, columns=("view", "images", "instances",
                                             "map50", "map50_95", "recall")))

    lines.append("")
    lines.append("## Per weather preset, visible ground truth (mAP valid, lower bound)")
    lines.append("")
    lines.append("_Boxes beyond the visibility cutoff are removed from these "
                 "labels, so a correct detection of a removed object counts as a "
                 "false positive. Treat the result as a lower bound._")
    lines.append("")
    lines.append("| view | images | GT instances | mAP50 | mAP50-95 | recall |")
    lines.append("|---|---|---|---|---|---|")
    for row in rows:
        if row["kind"] != KIND_WEATHER_VISIBLE:
            continue
        lines.append(_row_line(row, columns=("view", "images", "instances",
                                             "map50", "map50_95", "recall")))

    lines.append("")
    lines.append("## Out-of-distribution map (unseen during training)")
    lines.append("")
    lines.append("| view | images | GT instances | mAP50 | mAP50-95 | precision | recall |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        if row["kind"] != KIND_OOD:
            continue
        lines.append(_row_line(row))

    lines.append("")
    lines.append("## Per distance band (recall only)")
    lines.append("")
    lines.append(f"_{BAND_NOTE}: an out-of-band detection counts as a false "
                 "positive, so precision and mAP would be artefacts._")
    lines.append("")
    lines.append("| view | images | GT instances | recall |")
    lines.append("|---|---|---|---|")
    for row in rows:
        if row["kind"] != KIND_BAND:
            continue
        lines.append(_row_line(row, columns=("view", "images", "instances", "recall")))

    lines.append("")
    return "\n".join(lines)


def _row_line(row: dict, columns: tuple[str, ...] = (
        "view", "images", "instances", "map50", "map50_95", "precision", "recall")) -> str:
    cells = []
    for column in columns:
        value = row.get(column)
        if isinstance(value, float):
            cells.append(f"{value:.4f}")
        elif value is None:
            cells.append("n/a")
        else:
            cells.append(str(value))
    return "| " + " | ".join(cells) + " |"


def _at(values, position: int) -> float | None:
    try:
        return float(values[position])
    except (IndexError, TypeError, ValueError):
        return None


def per_class_rows(index, ap50, maps, recalls,
                   class_names: dict[int, str]) -> list[dict]:
    """Assembles the per-class table from ultralytics' parallel arrays.

    Kept pure so it can be tested without a model: the arrays come from
    `results.box.ap_class_index`, `.ap50`, `.maps` and `.r`.
    """
    rows = []
    if index is None:
        return rows
    for position, class_id in enumerate(index):
        rows.append({
            "class": class_names.get(int(class_id), str(class_id)),
            "map50": _at(ap50, position),
            "map50_95": _at(maps, position),
            "recall": _at(recalls, position) if recalls is not None else None,
        })
    return rows


def evaluate_view(model, view: Path, kind: str, device: str,
                  imgsz: int | None = None, conf: float | None = None,
                  workers: int = 0) -> dict:
    images, instances = count_val_assets(view)
    kwargs = {}
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    if conf is not None:
        kwargs["conf"] = conf
    result = model.val(data=str(view / "dataset.yaml"), split="val",
                       device=device, verbose=False, plots=False,
                       workers=workers, **kwargs)
    results_dict = getattr(result, "results_dict", {}) or {}
    box = getattr(result, "box", None)
    per_class = per_class_rows(
        getattr(box, "ap_class_index", []),
        getattr(box, "ap50", []),
        getattr(box, "maps", []),
        getattr(box, "r", None),
        CLASS_NAMES,
    )
    row = {
        "view": view.name,
        "kind": kind,
        "images": images,
        "instances": instances,
        "map50": results_dict.get(METRIC_KEYS["map50"]),
        "map50_95": results_dict.get(METRIC_KEYS["map50_95"]),
        "precision": results_dict.get(METRIC_KEYS["precision"]),
        "recall": results_dict.get(METRIC_KEYS["recall"]),
        "per_class": per_class,
    }
    return sanitize_row(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a detector on every view")
    parser.add_argument("--model", required=True)
    parser.add_argument("--views-root", default=None,
                        help="defaults to runs/<user>/views")
    parser.add_argument("--device", default="auto",
                        help="cuda:N, or auto for the fastest free GPU")
    parser.add_argument("--tag", default=None,
                        help="suffix for the output directory; use it whenever the "
                             "same checkpoint is evaluated on a different views root, "
                             "otherwise the two results overwrite each other")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="inference size; defaults to the size the model was trained at")
    parser.add_argument("--conf", type=float, default=None,
                        help="confidence threshold; defaults to ultralytics' validation value")
    parser.add_argument("--workers", type=int, default=8,
                        help="dataloader workers for the val split")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing metrics.json in the output directory")
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")

    device = args.device
    if str(device).lower() in ("auto", "cuda"):
        gpus = query_gpus()
        if not gpus:
            device = "cpu"
        else:
            choice = pick_gpu(gpus)
            device = f"cuda:{choice.index}"
            print(f"evaluating on {choice.describe()}", file=sys.stderr)
    else:
        print(f"evaluating on {device}", file=sys.stderr)

    views_root = Path(args.views_root) if args.views_root else Path("runs") / _user() / "views"
    if not views_root.is_dir():
        raise SystemExit(f"views root not found: {views_root}")

    from ultralytics import YOLO

    model = YOLO(str(model_path))

    rows: list[dict] = []
    missing: list[str] = []

    planned: list[tuple[Path, str]] = []
    overall = views_root / "train-visible"
    if overall.is_dir():
        planned.append((overall, KIND_OVERALL))
    else:
        missing.append("train-visible")

    for view in sorted(views_root.glob("weather_*")):
        if view.name.endswith("_visible"):
            continue
        planned.append((view, KIND_WEATHER))
    if not list(views_root.glob("weather_*")):
        missing.append("weather_*")

    for view in sorted(views_root.glob("weather_*_visible")):
        planned.append((view, KIND_WEATHER_VISIBLE))

    ood = views_root / "ood"
    if ood.is_dir():
        planned.append((ood, KIND_OOD))

    for name in ("band_0_12", "band_12_25", "band_25_plus"):
        view = views_root / name
        if view.is_dir():
            planned.append((view, KIND_BAND))
        else:
            missing.append(name)

    for view, kind in planned:
        print(f"evaluating {view.name} ({kind}) ...", file=sys.stderr)
        rows.append(evaluate_view(model, view, kind, device,
                                  imgsz=args.imgsz, conf=args.conf,
                                  workers=args.workers))

    # Include the run name: every run produces a weights/best.pt, so the bare
    # stem would make different runs overwrite each other's evaluation. The tag
    # does the same for the same checkpoint scored on a different views root:
    # without it the v6-on-v7 numbers silently replace the v6-on-v6 ones that
    # the report cites.
    name = f"{model_path.parent.parent.name}_{model_path.stem}"
    if args.tag:
        name = f"{name}@{args.tag}"
    out_dir = run_dir(f"eval/{name}")
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists() and not args.overwrite:
        raise SystemExit(
            f"{metrics_path} already exists; pass --tag <views> or --overwrite "
            "instead of overwriting a result the report may cite")
    (out_dir / "metrics.json").write_text(json.dumps(
        {"model": str(model_path), "device": device, "views_root": str(views_root),
         "tag": args.tag, "imgsz": args.imgsz, "conf": args.conf,
         "rows": rows, "missing": missing}, indent=2))
    (out_dir / "report.md").write_text(build_markdown(rows, missing))

    print(build_markdown(rows, missing))
    print(f"\nwritten to {out_dir.resolve()}")
    return 0


def _user() -> str:
    from carla_utils.paths import user_name
    return user_name()


if __name__ == "__main__":
    sys.exit(main())
