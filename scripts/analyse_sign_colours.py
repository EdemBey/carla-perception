"""Calibrate the colour rules on the sign/light dataset.

The route rule uses a colour heuristic, so it must be checked against labels
that already exist: every light box in ``meta.jsonl`` carries its true state.
This reports, for a range of thresholds, how often the crop's dominant colour
matches the true state, and the distribution of the red fraction over sign
crops (a stop sign is solid red; a speed limit is a red ring).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.signs import colour_fractions, crop  # noqa: E402
from perception.types import Box  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate the colour rules")
    parser.add_argument("--data", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--max-images", type=int, default=300)
    args = parser.parse_args(argv)

    import cv2

    data = Path(args.data)
    raw = Path(args.raw)
    meta = {}
    for line in (raw / "signs" / "meta.jsonl").read_text().splitlines():
        record = json.loads(line)
        meta[record["stem"]] = record

    images = sorted((data / "images" / "val").glob("*"))[:args.max_images]
    light_pairs = []
    sign_red = []
    for image_path in images:
        record = meta.get(image_path.stem)
        if record is None:
            continue
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        for item in record["lights"]:
            x1, y1, x2, y2 = item["box"]
            box = Box(x1, y1, x2, y2, 1.0, 1)
            light_pairs.append((colour_fractions(crop(frame, box)), item["state"].lower()))
        for item in record["signs"]:
            x1, y1, x2, y2 = item["box"]
            box = Box(x1, y1, x2, y2, 1.0, 0)
            sign_red.append(colour_fractions(crop(frame, box))["red"])

    print("lights:", len(light_pairs), "signs:", len(sign_red))
    for threshold in (0.005, 0.01, 0.02, 0.04, 0.08):
        correct = 0
        unknown = 0
        confusion = Counter()
        for fractions, truth in light_pairs:
            colour = max(fractions, key=fractions.get)
            if fractions[colour] < threshold:
                predicted = "unknown"
                unknown += 1
            else:
                predicted = colour
            confusion[(truth, predicted)] += 1
            if predicted == truth:
                correct += 1
        total = len(light_pairs) or 1
        print(f"threshold {threshold:.3f}: accuracy {correct/total:.3f}, "
              f"unknown {unknown/total:.2f}")
        if threshold in (0.01, 0.04):
            for (truth, predicted), count in sorted(confusion.items()):
                print(f"   {truth:8s} -> {predicted:8s} {count}")

    if sign_red:
        values = np.array(sign_red)
        print("sign red fraction percentiles:",
              {p: round(float(np.percentile(values, p)), 3)
               for p in (10, 25, 50, 75, 90, 95, 99)})
        print("share above 0.20/0.35/0.50:",
              round(float((values > 0.20).mean()), 3),
              round(float((values > 0.35).mean()), 3),
              round(float((values > 0.50).mean()), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
