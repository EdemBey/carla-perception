#!/usr/bin/env python
"""dump_val_predictions.py - raw detections for the figures, and the crop strip.

Why this exists
---------------
The metrics.json files hold aggregates: mAP per view, recall per band. The
figures that the report needs next - recall against threshold, recall against
distance in fine bins, and a picture of what a pedestrian looks like at four
ranges in two weathers - need the individual detections and the individual
ground-truth boxes. This script writes both, once, so that every figure can be
recomputed offline without touching the GPU again.

Output
------
  <out>/val_predictions.jsonl   one line per validation image:
      {"image": stem, "weather": "ClearNoon",
       "gts":   [[cls, x1, y1, x2, y2, range_m], ...],
       "preds": [[cls, conf, x1, y1, x2, y2], ...]}
    Boxes are normalised to the image. range_m is the depth at the bottom edge
    of the box (the feet, for a pedestrian), in metres, or null when the depth
    buffer has no return there.

  <out>/fig_pedestrian_strip.png  two rows (ClearNoon, DenseFog) by four
    columns (about 20, 30, 40 and 50 m of range), each crop drawn with the
    ground-truth box and its range.

Ground truth is the unfiltered physical view (`views_v7/train-visible`, val
side), the same one the report's headline numbers use. Weather comes from the
`weather_*` views, which partition the same val images.

Usage
-----
    .venv/bin/python scripts/dump_val_predictions.py \
        --model runs/stud-edem/train/v7_yolo26s/weights/best.pt \
        --views runs/stud-edem/views_v7 \
        --dataset /srv/carla/carla-project/dataset_v7 \
        --out runs/stud-edem/figures --device cuda:1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TARGET_RANGES_M = (20.0, 30.0, 40.0, 50.0)
STRIP_WEATHERS = ("ClearNoon", "DenseFog")


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, cx, cy, w, h = parts[:5]
        cx, cy, w, h = float(cx), float(cy), float(w), float(h)
        rows.append((int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return rows


def range_at(depth: np.ndarray, x1: float, y1: float, x2: float, y2: float,
             width: int, height: int) -> float | None:
    """Depth in metres at the bottom edge of the box, averaged over a few columns.

    The bottom edge is where the object meets the road, which is the point the
    camera can place most reliably and the one Appendix A uses.
    """
    row = int(round((y2 - 0.01) * (height - 1)))
    row = max(0, min(height - 1, row))
    centre = int(round((x1 + x2) / 2 * (width - 1)))
    half = max(1, int((x2 - x1) * width * 0.15))
    columns = [c for c in range(centre - half, centre + half + 1) if 0 <= c < width]
    if not columns:
        return None
    values = depth[row, columns].astype(np.float32)
    values = values[np.isfinite(values) & (values > 0.1) & (values < 900.0)]
    if values.size == 0:
        return None
    return float(np.median(values))


def weather_index(views: Path) -> dict[str, str]:
    """Maps a validation image stem to its weather preset."""
    index: dict[str, str] = {}
    for view in sorted(views.glob("weather_*")):
        if view.name.endswith("_visible"):
            continue
        preset = view.name.split("_", 1)[1]
        for label in (view / "labels" / "val").glob("*.txt"):
            index[label.stem] = preset
    return index


def make_strip(records: list[dict], images_dir: Path, out_png: Path) -> None:
    """Two weathers by four ranges, cropped from the validation frames."""
    from PIL import Image, ImageDraw, ImageFont

    picked: dict[tuple[str, float], dict] = {}
    for record in records:
        weather = record.get("weather")
        if weather not in STRIP_WEATHERS:
            continue
        for gt in record["gts"]:
            cls, x1, y1, x2, y2, rng = gt
            if cls != 0 or rng is None:
                continue
            height_px = (y2 - y1) * 720
            if height_px < 9:
                continue
            for target in TARGET_RANGES_M:
                key = (weather, target)
                if key in picked:
                    continue
                if abs(rng - target) <= 1.5:
                    picked[key] = {"record": record, "gt": gt,
                                   "error": abs(rng - target)}
                elif key not in picked and abs(rng - target) <= 4.0:
                    picked.setdefault(key, {"record": record, "gt": gt,
                                            "error": abs(rng - target)})

    half_w, up, down = 70, 96, 24
    cell_w, cell_h, header = 480, 500, 52
    grid = Image.new("RGB", (cell_w * len(TARGET_RANGES_M), cell_h * len(STRIP_WEATHERS)),
                     (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    captions = []

    for row, weather in enumerate(STRIP_WEATHERS):
        for col, target in enumerate(TARGET_RANGES_M):
            cell = picked.get((weather, target))
            ox, oy = col * cell_w, row * cell_h
            if cell is None:
                captions.append((ox, oy, f"{weather}: none near {target:.0f} m"))
                continue
            record, gt = cell["record"], cell["gt"]
            cls, x1, y1, x2, y2, rng = gt
            src = images_dir / f"{record['image']}.jpg"
            if not src.exists():
                captions.append((ox, oy, f"{weather}: frame missing on disk"))
                continue
            with Image.open(src) as img:
                width, height = img.size
                bx1, by1 = x1 * width, y1 * height
                bx2, by2 = x2 * width, y2 * height
                cx = int(round((bx1 + bx2) / 2))
                base = int(round(by2))
                left = max(0, cx - half_w)
                top = max(0, base - (up + down))
                crop = img.convert("RGB").crop((left, top,
                                                min(width, cx + half_w),
                                                min(height, base + down)))
                scale = cell_w / crop.width
                crop = crop.resize((cell_w, max(1, int(round(crop.height * scale)))))
                grid.paste(crop, (ox, oy + header))
                draw.rectangle([ox + (bx1 - left) * scale, oy + header + (by1 - top) * scale,
                                ox + (bx2 - left) * scale, oy + header + (by2 - top) * scale],
                               outline=(0, 220, 90), width=2)
                captions.append((ox, oy,
                                 f"{weather}   {rng:.0f} m   box {(by2 - by1):.0f} px"))

    # Captions last, on a white band, so that they never sit on a crop.
    for ox, oy, text in captions:
        draw.rectangle([ox, oy, ox + cell_w - 1, oy + header - 1], fill=(255, 255, 255))
        draw.text((ox + 10, oy + 10), text, fill=(0, 0, 0), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_png)
    print("wrote", out_png)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--views", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from ultralytics import YOLO

    views = Path(args.views)
    dataset = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_images = sorted((views / "train-visible" / "images" / "val").glob("*.jpg"))
    if args.limit:
        val_images = val_images[: args.limit]
    weather = weather_index(views)
    model = YOLO(args.model)

    records: list[dict] = []
    out_path = out_dir / "val_predictions.jsonl"
    with out_path.open("w") as handle:
        for index, path in enumerate(val_images, 1):
            result = model.predict(
                str(path), imgsz=args.imgsz, conf=0.01, iou=0.7, max_det=100,
                device=args.device, verbose=False,
            )[0]
            if index % 500 == 0:
                print(f"{index}/{len(val_images)}", flush=True)
                handle.flush()
            stem = path.stem
            height, width = result.orig_shape
            gts = []
            depth_path = dataset / "depth" / "val" / f"{stem}.npy"
            depth = np.load(depth_path) if depth_path.exists() else None
            for cls, x1, y1, x2, y2 in read_label(
                    views / "train-visible" / "labels" / "val" / f"{stem}.txt"):
                rng = range_at(depth, x1, y1, x2, y2, width, height) if depth is not None else None
                gts.append([cls, x1, y1, x2, y2, rng])
            preds = []
            boxes = result.boxes
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                conf = boxes.conf.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
                    preds.append([int(k), float(c), float(x1) / width, float(y1) / height,
                                  float(x2) / width, float(y2) / height])
            record = {"image": stem, "weather": weather.get(stem), "gts": gts, "preds": preds}
            records.append(record)
            handle.write(json.dumps(record) + "\n")

    print(f"wrote {out_path} ({len(records)} images)")
    make_strip(records, views / "train-visible" / "images" / "val",
               out_dir / "fig_pedestrian_strip.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
