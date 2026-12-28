"""``has_tile_target`` must answer exactly ``encode_tile_target_mask(...).any()``
for every action and unit type, including the Port shortcut."""

from __future__ import annotations

import numpy as np
import pytest

from openfront_il.features.action_encoder import (
    ACTION_TYPES,
    UNIT_TYPES,
    encode_tile_target_mask,
    has_tile_target,
)
from openfront_il.features.observation_encoder import SPATIAL_CHANNELS


def _spatial(rng: np.random.Generator, density: dict[str, float]) -> np.ndarray:
    spatial = np.zeros((len(SPATIAL_CHANNELS), 24, 24), dtype=np.uint8)
    for name, p in density.items():
        spatial[SPATIAL_CHANNELS.index(name)] = rng.random((24, 24)) < p
    return spatial


# From "everything possible" to edge cases where a rule has no tile at all
# (no land, nothing owned, owned land but no owned shore, all owned...).
CASES = [
    {"is_land": 0.6, "is_shoreline": 0.2, "owned_by_viewer": 0.3, "owned_by_ally": 0.1, "owned_by_enemy": 0.2},
    {"is_land": 0.0},
    {"is_land": 1.0, "owned_by_viewer": 1.0},
    {"is_land": 1.0, "owned_by_viewer": 0.5, "is_shoreline": 0.0},
    {"is_land": 1.0, "owned_by_enemy": 1.0},
    {"is_land": 0.5, "is_shoreline": 0.01, "owned_by_viewer": 0.05},
    {},
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_matches_the_full_mask_for_every_action_and_unit(case: int) -> None:
    rng = np.random.default_rng(case)
    for _ in range(5):
        spatial = _spatial(rng, CASES[case])
        for action in range(len(ACTION_TYPES)):
            for unit in range(len(UNIT_TYPES)):
                expected = bool(encode_tile_target_mask(spatial, action, unit).any())
                assert has_tile_target(spatial, action, unit) == expected, (
                    ACTION_TYPES[action],
                    UNIT_TYPES[unit],
                )


def test_port_needs_an_owned_shore_tile() -> None:
    spatial = np.zeros((len(SPATIAL_CHANNELS), 8, 8), dtype=np.uint8)
    build, port = ACTION_TYPES.index("build_unit"), UNIT_TYPES.index("Port")
    spatial[SPATIAL_CHANNELS.index("is_land")] = 1
    spatial[SPATIAL_CHANNELS.index("owned_by_viewer"), :4] = 1
    spatial[SPATIAL_CHANNELS.index("is_shoreline"), 7] = 1  # shore, but not ours
    assert not has_tile_target(spatial, build, port)
    spatial[SPATIAL_CHANNELS.index("is_shoreline"), 3, 3] = 1  # one owned shore tile
    assert has_tile_target(spatial, build, port)
