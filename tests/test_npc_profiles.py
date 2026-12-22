"""Unit tests for the NPC behavioural profiles."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carla_utils.npc_profiles import (  # noqa: E402
    NPC_PROFILES,
    PROFILE_MIXES,
    choose_profile,
)


def test_all_mixes_reference_known_profiles() -> None:
    for weights in PROFILE_MIXES.values():
        for name, weight in weights:
            assert name in NPC_PROFILES
            assert weight > 0.0


def test_single_profile_mix_is_deterministic() -> None:
    for name in ("cautious", "normal", "aggressive"):
        assert choose_profile(name, random.Random(0)).name == name


def test_mixed_profile_is_reproducible() -> None:
    first_rng = random.Random(7)
    second_rng = random.Random(7)
    first = [choose_profile("mixed", first_rng).name for _ in range(20)]
    second = [choose_profile("mixed", second_rng).name for _ in range(20)]
    assert first == second


def test_mixed_profile_covers_all_drivers() -> None:
    rng = random.Random(1)
    names = {choose_profile("mixed", rng).name for _ in range(200)}
    assert names == {"cautious", "normal", "aggressive"}


def test_unknown_mix_raises() -> None:
    try:
        choose_profile("reckless", random.Random(0))
    except ValueError:
        return
    raise AssertionError("unknown mix should raise ValueError")


def test_aggressive_is_faster_and_closer_than_cautious() -> None:
    cautious = NPC_PROFILES["cautious"]
    aggressive = NPC_PROFILES["aggressive"]
    assert aggressive.speed_difference_pct < cautious.speed_difference_pct
    assert aggressive.leading_distance_m < cautious.leading_distance_m
