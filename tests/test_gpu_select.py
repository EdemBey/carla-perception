"""Unit tests for choosing a training GPU (no CUDA, no model).

Regression guard: the trainer used to hard-code ``cuda:1`` even when the
faster card was idle, which made every run about three times longer than it
needed to be.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import carla_utils.gpu as gpu_module  # noqa: E402
from carla_utils.gpu import Gpu, pick_gpu  # noqa: E402

FAST = Gpu(index=0, name="NVIDIA GeForce RTX 5070 Ti",
           capability=(12, 0), total_gb=16.3, free_gb=15.9)
SLOW = Gpu(index=1, name="NVIDIA GeForce RTX 2080 Ti",
           capability=(7, 5), total_gb=11.3, free_gb=10.9)


def test_fastest_free_card_wins() -> None:
    assert pick_gpu([FAST, SLOW]).index == 0


def test_busy_fast_card_falls_back_to_the_other_one() -> None:
    busy_fast = replace(FAST, free_gb=0.7)

    assert pick_gpu([busy_fast, SLOW]).index == 1


def test_a_card_with_another_training_run_is_not_free() -> None:
    # The 2080 Ti shows ~5.5 GB free while it trains yolo26s at batch 16, so a
    # second run must not squeeze onto it.
    with pytest.raises(RuntimeError, match="no GPU with"):
        pick_gpu([replace(SLOW, free_gb=5.5)])


def test_more_memory_breaks_a_capability_tie() -> None:
    small = replace(FAST, index=1, total_gb=8.0)
    large = replace(FAST, index=0, total_gb=16.0)

    assert pick_gpu([small, large]).index == 0


def test_no_free_card_raises_instead_of_sharing() -> None:
    with pytest.raises(RuntimeError, match="no GPU with"):
        pick_gpu([replace(FAST, free_gb=0.0), replace(SLOW, free_gb=5.5)])


def test_no_cuda_devices_raise() -> None:
    with pytest.raises(RuntimeError, match="no CUDA devices"):
        pick_gpu([])


def test_device_string_carries_an_explicit_index(monkeypatch) -> None:
    monkeypatch.setattr(gpu_module, "query_gpus", lambda: [SLOW, FAST])

    assert gpu_module.pick_training_device() == "cuda:0"


def test_no_cuda_returns_none_so_the_caller_can_fall_back(monkeypatch) -> None:
    monkeypatch.setattr(gpu_module, "query_gpus", lambda: [])

    assert gpu_module.pick_training_device() is None


def test_describe_names_the_architecture_and_free_memory() -> None:
    text = FAST.describe()

    assert "cuda:0" in text
    assert "sm_120" in text
    assert "15.9 GB free" in text
