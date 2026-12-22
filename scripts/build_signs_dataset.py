"""Build a two-class YOLO dataset from a collection plus its sign labels.

The images come from the main dataset (hard-linked, not copied); the labels come
from ``--signs-out``. The split is per episode, so consecutive frames of one
drive never sit on both sides of the boundary.

Usage:
    python scripts/build_signs_dataset.py \
        --dataset runs/<user>/signs_raw \
        --out runs/<user>/signs_dataset
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

EPISODE_RE = re.compile(r"ep(\d+)_f(\d+)")
NAMES = {0: "traffic_sign", 1: "traffic_light"}


def split_episodes(episodes: list[int], seed: int = 42,
                   val_fraction: float = 0.2) -> tuple[set[int], set[int]]:
    unique = sorted(set(episodes))
    random.Random(seed).shuffle(unique)
    n_val = max(1, int(round(len(unique) * val_fraction)))
    return set(unique[n_val:]), set(unique[:n_val])


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    os.link(src, dst)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the sign/light dataset")
    parser.add_argument("--dataset", required=True,
                        help="collection output: images/, labels/ and signs labels/")
    parser.add_argument("--signs", default=None,
                        help="sign labels dir; defaults to <dataset>/../../signs/labels")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    root = Path(args.dataset)
    signs_root = Path(args.signs) if args.signs else root / "signs"
    label_dir = signs_root / "labels"
    if not label_dir.is_dir():
        raise SystemExit(f"sign labels not found: {label_dir}")

    images = sorted((root / "images").rglob("*"))
    images = [path for path in images if path.suffix.lower() in (".jpg", ".png")]
    episodes = []
    for path in images:
        match = EPISODE_RE.search(path.stem)
        if match:
            episodes.append(int(match.group(1)))
    train_eps, val_eps = split_episodes(episodes, args.seed)

    out = Path(args.out)
    counts = {"train": 0, "val": 0}
    per_class = {0: 0, 1: 0}
    for path in images:
        match = EPISODE_RE.search(path.stem)
        if not match:
            continue
        episode = int(match.group(1))
        split = "val" if episode in val_eps else "train"
        sign_label = label_dir / f"{path.stem}.txt"
        if not sign_label.exists():
            continue
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        link(path, out / "images" / split / path.name)
        link(sign_label, out / "labels" / split / sign_label.name)
        counts[split] += 1
        for line in sign_label.read_text().splitlines():
            parts = line.split()
            if parts:
                per_class[int(parts[0])] = per_class.get(int(parts[0]), 0) + 1

    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {key}: {value}\n" for key, value in NAMES.items()))
    summary = {
        "images": counts,
        "episodes": {"train": len(train_eps), "val": len(val_eps)},
        "instances": {NAMES[key]: value for key, value in sorted(per_class.items())},
        "out": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
