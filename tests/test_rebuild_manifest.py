"""Unit tests for the manifest rebuilder (no dataset, no simulator)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import rebuild_manifest as rm  # noqa: E402


def _make(dataset: Path, split: str, episode: int, frame: int,
          lines: list[str]) -> None:
    stem = f"ep{episode:03d}_f{frame:06d}"
    (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
    (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
    (dataset / "images" / split / f"{stem}.jpg").write_text("")
    (dataset / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))


def test_counts_frames_and_episodes(tmp_path: Path) -> None:
    _make(tmp_path, "train", 1, 0, ["0 0.5 0.5 0.1 0.1"])
    _make(tmp_path, "train", 1, 1, [])
    _make(tmp_path, "val", 2, 0, ["2 0.5 0.5 0.2 0.2", "2 0.4 0.4 0.1 0.1"])

    counters = rm.scan(tmp_path)

    assert counters["frames"] == 3
    assert counters["train"] == 2
    assert counters["val"] == 1
    assert counters["empty"] == 1
    assert set(counters["episodes"]) == {"1", "2"}
    assert counters["episodes"]["2"]["objects"] == 2


def test_class_counts_match_the_label_files(tmp_path: Path) -> None:
    _make(tmp_path, "train", 1, 0, ["0 0.5 0.5 0.1 0.1",
                                    "0 0.6 0.6 0.1 0.1",
                                    "3 0.5 0.5 0.2 0.2"])

    counters = rm.scan(tmp_path)

    assert counters["class_counts"]["pedestrian"] == 2
    assert counters["class_counts"]["truck"] == 1
    assert "car" not in counters["class_counts"]


def test_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    _make(tmp_path, "train", 1, 0, [])
    (tmp_path / "manifest.json").write_text("{}")

    with pytest.raises(SystemExit):
        rm.main(["--dataset", str(tmp_path)])


def test_force_overwrites_and_writes_yaml(tmp_path: Path) -> None:
    _make(tmp_path, "train", 1, 0, [])
    (tmp_path / "manifest.json").write_text('{"chunks": 7}')

    assert rm.main(["--dataset", str(tmp_path), "--force"]) == 0

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["frames"] == 1
    assert manifest["chunks"] == 7          # preserved from the previous file
    text = (tmp_path / "dataset.yaml").read_text()
    for name in ("pedestrian", "cyclist", "car", "truck", "motorcycle"):
        assert name in text


def test_missing_images_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        rm.main(["--dataset", str(tmp_path)])
