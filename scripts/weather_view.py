#!/usr/bin/env python
"""Materialise one weather as a directory of symlinks, for browsing only.

Training and evaluation should use ``by_weather/<Weather>/*.yaml`` directly;
this script exists for the case where someone wants to scroll through the
frames in a file manager.

    python scripts/weather_view.py HardRain /tmp/hardrain

The destination gets ``road/`` and ``signs/`` directories of symlinks plus a
``samples`` link. Nothing is copied.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

VIEWS = Path("/srv/carla/carla-project/data/datasets/by_weather")


def link(source: Path, target: Path) -> None:
    if target.is_symlink() or target.exists():
        target.unlink()
    os.symlink(os.path.relpath(source, target.parent), target)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    weather, destination = argv[1], Path(argv[2])
    view = VIEWS / weather
    if not view.is_dir():
        print(f"no such weather view: {view}")
        return 1
    destination.mkdir(parents=True, exist_ok=True)

    total = 0
    for source_name, target_name in (("road_v7", "road"), ("signs", "signs")):
        target_dir = destination / target_name
        target_dir.mkdir(exist_ok=True)
        for split in ("train", "val"):
            listing = view / f"{source_name}_{split}.txt"
            if not listing.exists():
                continue
            for line in listing.read_text().splitlines():
                path = Path(line.strip())
                if not path.name:
                    continue
                link(path, target_dir / f"{split}_{path.name}")
                total += 1
    if (view / "samples").is_dir():
        link(view / "samples", destination / "samples")
    print(f"{weather}: {total} frames linked into {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
