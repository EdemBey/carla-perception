#!/usr/bin/env python
"""make_report_figures.py - the figures that the report quotes, from the dump.

Input: runs/<user>/figures/val_predictions.jsonl, written by
scripts/dump_val_predictions.py (raw detections and ground-truth boxes for the
v7 validation split, with the range of every box from the depth buffer).

Output: PDF figures for report/img/, plus figures/values.json with every number
that the captions quote, so that no figure carries a value that is not in a
file.

    fig_threshold.pdf     recall and false positives per image against the
                          confidence threshold, pedestrian class
    fig_recall_range.pdf  recall against range in 5 m bins, per weather preset

Usage:
    python scripts/make_report_figures.py --dump runs/stud-edem/figures/val_predictions.jsonl \
        --out runs/stud-edem/figures
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PEDESTRIAN = 0
IOU_THRESHOLD = 0.5
OPERATING_TAU = 0.45
WEATHERS = ("ClearNoon", "HardRain", "ClearNight", "DenseFog")
RANGE_BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30),
              (30, 35), (35, 40), (40, 45), (45, 50), (50, 60), (60, 80)]
WEATHER_BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 80)]
MIN_WEATHER_SAMPLES = 25


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "mathtext.fontset": "cm",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def match(image: dict) -> list[dict]:
    """Greedy one-to-one match at the full precision of the dump.

    Detections are processed in descending confidence, so the match is the same
    at every threshold: raising the threshold can only remove detections from
    the end of the order, never change the ones before it.
    """
    gts = [gt for gt in image["gts"] if gt[0] == PEDESTRIAN]
    used = [False] * len(gts)
    out = []
    for pred in sorted((p for p in image["preds"] if p[0] == PEDESTRIAN),
                       key=lambda p: -p[1]):
        best, best_iou = -1, IOU_THRESHOLD
        for index, gt in enumerate(gts):
            if used[index]:
                continue
            score = iou(pred[2:6], gt[1:5])
            if score >= best_iou:
                best, best_iou = index, score
        if best >= 0:
            used[best] = True
        out.append({"conf": pred[1], "gt": best, "range": gts[best][5] if best >= 0 else None})
    return out


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def threshold_curve(images: list[dict], taus: list[float]) -> dict:
    matches = [match(image) for image in images]
    total_gt = sum(len([g for g in image["gts"] if g[0] == PEDESTRIAN]) for image in images)
    recall, false_positives = [], []
    for tau in taus:
        found = fp = 0
        for matched in matches:
            for entry in matched:
                if entry["conf"] < tau:
                    continue
                if entry["gt"] >= 0:
                    found += 1
                else:
                    fp += 1
        recall.append(found / total_gt if total_gt else 0.0)
        false_positives.append(fp / len(images))
    return {"tau": taus, "recall": recall, "fp_per_image": false_positives,
            "images": len(images), "gt": total_gt}


def plot_threshold(curve: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    recall_line, = ax.plot(curve["tau"], curve["recall"], color="#1f4e79",
                           marker="o", ms=2.5, lw=1.4,
                           label="recall (IoU 0.5)")
    ax.set_xlabel(r"confidence threshold $\tau$")
    ax.set_ylabel("recall")
    ax.set_xlim(0.02, 1.0)
    ax.set_ylim(0, 1)

    other = ax.twinx()
    fp_line, = other.plot(curve["tau"], curve["fp_per_image"], color="#a33a12",
                          ls="--", marker="s", ms=2.2, lw=1.2,
                          label="false pedestrians per image")
    other.set_ylabel("false pedestrians per image")
    other.set_ylim(bottom=0)
    other.spines["top"].set_visible(False)

    index = min(range(len(curve["tau"])), key=lambda i: abs(curve["tau"][i] - OPERATING_TAU))
    ax.plot([curve["tau"][index]], [curve["recall"][index]], "o", ms=6,
            color="#1f4e79", mec="white", mew=1.0, zorder=5)
    other.plot([curve["tau"][index]], [curve["fp_per_image"][index]], "s", ms=5,
               color="#a33a12", mec="white", mew=1.0, zorder=5)

    ax.axvline(OPERATING_TAU, color="black", lw=0.8, ls=":")
    ax.annotate(rf"$\tau = {OPERATING_TAU}$", xy=(OPERATING_TAU, 0.99),
                xytext=(OPERATING_TAU + 0.03, 0.99), va="top", fontsize=8)

    ax.legend([recall_line, fp_line], [recall_line.get_label(), fp_line.get_label()],
              loc="upper right", frameon=False, bbox_to_anchor=(1.0, 0.86))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def range_curve(images: list[dict], tau: float) -> dict:
    matches = {image["image"]: match(image) for image in images}
    totals = defaultdict(int)
    found = defaultdict(int)
    for image in images:
        weather = image.get("weather")
        detections_by_gt = {entry["gt"]: entry["conf"]
                            for entry in matches[image["image"]] if entry["gt"] >= 0}
        for index, gt in enumerate(g for g in image["gts"] if g[0] == PEDESTRIAN):
            rng = gt[5]
            if rng is None:
                continue
            bins = RANGE_BINS
            for low, high in bins:
                if low <= rng < high:
                    key = (weather, low, high)
                    totals[key] += 1
                    if detections_by_gt.get(index, 0.0) >= tau:
                        found[key] += 1
                    break

    overall_totals = defaultdict(int)
    overall_found = defaultdict(int)
    for (weather, low, high), value in totals.items():
        overall_totals[(low, high)] += value
        overall_found[(low, high)] += found[(weather, low, high)]

    def series(total_map, found_map, weather_key=None, bins=RANGE_BINS, minimum=12):
        points = []
        for low, high in bins:
            key = (weather_key, low, high) if weather_key else (low, high)
            n = total_map[key]
            if n < minimum:
                continue
            points.append({"low": low, "high": high, "centre": (low + high) / 2,
                           "recall": found_map[key] / n, "n": n})
        return points

    # Weather curves use wider bins: ten metres holds enough pedestrians to
    # keep the line readable, and the visible limit is a ten-metre question.
    weather_totals = defaultdict(int)
    weather_found = defaultdict(int)
    for (weather, low, high), value in totals.items():
        for wlow, whigh in WEATHER_BINS:
            if wlow <= low < whigh:
                weather_totals[(weather, wlow, whigh)] += value
                weather_found[(weather, wlow, whigh)] += found[(weather, low, high)]
                break

    per_weather = {w: series(weather_totals, weather_found, w, WEATHER_BINS,
                             MIN_WEATHER_SAMPLES) for w in WEATHERS}
    overall = series(overall_totals, overall_found)
    return {"tau": tau, "overall": overall, "weather": per_weather}


def plot_range(curve: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    colours = {"ClearNoon": "#1f4e79", "HardRain": "#3b7a3b",
               "ClearNight": "#6a4c93", "DenseFog": "#a33a12"}
    for weather, points in curve["weather"].items():
        if not points:
            continue
        ax.plot([p["centre"] for p in points], [p["recall"] for p in points],
                marker="o", ms=3, lw=1.3, color=colours[weather],
                label=weather.replace("Clear", "Clear ").replace("Hard", "Hard "))
    if curve["overall"]:
        ax.plot([p["centre"] for p in curve["overall"]],
                [p["recall"] for p in curve["overall"]],
                color="black", lw=2.0, ls="--", label="all weather")
    ax.axvline(15.0, color="black", lw=0.7, ls=":")
    ax.annotate("fog visibility limit, 15 m", xy=(15.0, 0.30), xytext=(17.0, 0.14),
                fontsize=7.5)
    ax.set_xlabel("range to the pedestrian (m)")
    ax.set_ylabel(r"recall at $\tau = %s$" % curve["tau"])
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    style()
    images = load(Path(args.dump))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    taus = [round(0.05 * i, 2) for i in range(1, 20)]
    curve = threshold_curve(images, taus)
    plot_threshold(curve, out_dir / "fig_threshold.pdf")

    ranges = range_curve(images, OPERATING_TAU)
    plot_range(ranges, out_dir / "fig_recall_range.pdf")

    at_operating = next(i for i, tau in enumerate(taus) if abs(tau - OPERATING_TAU) < 1e-9)

    # The validation table quotes recall at the confidence that maximises F1,
    # which is not the operating threshold. Reporting that point here keeps the
    # figure and the table reconcilable.
    f1 = []
    for recall, fp in zip(curve["recall"], curve["fp_per_image"]):
        true_positive = recall * curve["gt"]
        precision = true_positive / (true_positive + fp * len(images)) if true_positive else 0.0
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    best = max(range(len(f1)), key=lambda i: f1[i])
    values = {
        "images": len(images),
        "gt_pedestrians": curve["gt"],
        "threshold": {
            "tau": taus,
            "recall": [round(v, 4) for v in curve["recall"]],
            "fp_per_image": [round(v, 3) for v in curve["fp_per_image"]],
            "at_operating": {
                "tau": OPERATING_TAU,
                "recall": round(curve["recall"][at_operating], 4),
                "fp_per_image": round(curve["fp_per_image"][at_operating], 3),
            },
            "at_max_f1": {
                "tau": taus[best],
                "recall": round(curve["recall"][best], 4),
                "fp_per_image": round(curve["fp_per_image"][best], 3),
                "f1": round(f1[best], 4),
            },
        },
        "range": ranges,
    }
    (out_dir / "values.json").write_text(json.dumps(values, indent=2))
    print(json.dumps(values["threshold"]["at_operating"], indent=2))
    print("overall recall by range:",
          [(p["centre"], round(p["recall"], 3), p["n"]) for p in ranges["overall"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
