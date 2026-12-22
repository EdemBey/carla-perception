"""gpu.py - choose a training GPU without stepping on CARLA.

Policy (see AGENTS.md): CARLA renders on the fastest card, because Unreal
needs it, and `jobs/lib.sh` therefore defaults to GPU 0. Training and
evaluation take the fastest card that is *free*: an idle simulator GPU costs
nothing to borrow, and while a collection is running the trainer falls back to
the other card instead of fighting it for memory.

The 5070 Ti (sm_120) is measured at ~98.8 TFLOP/s fp16 against ~27.7 for the
2080 Ti (sm_75), so hard-coding the 2080 Ti makes every run three times longer
than it needs to be.

The selection itself is pure and takes an injectable device list, so it is
testable without CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

# YOLO26s at 640 px, batch 16 with AMP needs roughly 5.5 GB. Leave headroom for
# the caching allocator and keep a second training run off an occupied card.
MIN_FREE_GB = 6.0


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    capability: tuple[int, int]
    total_gb: float
    free_gb: float

    @property
    def rank(self) -> tuple[int, int, float]:
        """Sort key: newer architecture first, then more memory."""
        return (self.capability[0], self.capability[1], self.total_gb)

    def describe(self) -> str:
        major, minor = self.capability
        return (f"cuda:{self.index} {self.name} "
                f"(sm_{major}{minor}, {self.total_gb:.1f} GB, "
                f"{self.free_gb:.1f} GB free)")


def query_gpus() -> list[Gpu]:
    """Reads every visible CUDA device, or an empty list without CUDA.

    ``torch.cuda.mem_get_info`` reports system-wide free memory, so another
    process's allocation (including CARLA's inside apptainer) is visible here.
    """
    if not torch.cuda.is_available():
        return []

    gpus: list[Gpu] = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        except (RuntimeError, OSError):
            free_bytes = total_bytes = props.total_memory
        gpus.append(Gpu(
            index=index,
            name=props.name,
            capability=(props.major, props.minor),
            total_gb=total_bytes / 1e9,
            free_gb=free_bytes / 1e9,
        ))
    return gpus


def pick_gpu(gpus: Iterable[Gpu], min_free_gb: float = MIN_FREE_GB) -> Gpu:
    """Fastest GPU with enough free memory.

    Raises instead of silently sharing a card: two trainers on one 11 GB card
    both slow down and one of them eventually runs out of memory.
    """
    candidates = [gpu for gpu in gpus if gpu.free_gb >= min_free_gb]
    if not candidates:
        seen = ", ".join(gpu.describe() for gpu in gpus) or "no CUDA devices"
        raise RuntimeError(
            f"no GPU with {min_free_gb:.1f} GB free ({seen}); wait for the "
            "other job to finish or pass --device cuda:N explicitly"
        )
    return max(candidates, key=lambda gpu: gpu.rank)


def pick_training_device(min_free_gb: float = MIN_FREE_GB) -> str | None:
    """Device string such as ``cuda:0``, or None when there is no free CUDA GPU.

    None means "let the caller fall back to MPS or CPU"; a busy GPU is not the
    same thing as no GPU, so that case raises from :func:`pick_gpu`.
    """
    gpus = query_gpus()
    if not gpus:
        return None
    return f"cuda:{pick_gpu(gpus, min_free_gb).index}"
