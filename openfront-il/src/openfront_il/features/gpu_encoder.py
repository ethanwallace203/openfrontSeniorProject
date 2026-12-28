"""Torch port of ``observation_encoder``'s whole-map work, so training can
run it on the GPU.

Why this exists: building one training example on the CPU was measured at
~176 ms on real maps (~3.3M tiles), and ~155 ms of that was whole-map
array work — the owner gather, border counts, land centroids, the
per-cell majority owner and the tile-target mask — while the parts that
can only run on a CPU (reading the tick, parsing its JSON, gzip-decoding
the tile state) were ~15 ms. So DataLoader workers now do only the CPU
part (``ExampleTable.raw_example``) and hand over the raw tile grid plus a
few small per-tick tables; the functions here do the rest on whatever
device their tensors are on.

Every function mirrors one numpy function in ``observation_encoder`` /
``action_encoder``, which stays the reference: play and evaluation still
use the numpy path, and ``tests/unit/features/test_gpu_encoder.py``
checks the two agree exactly on real ticks. The small per-tick tables
(``owner_bits_table``, ``unit_tile_bits``, ``player_candidate_scalars``)
are shared, not ported — they're Python loops over players and units,
which a GPU can't speed up.

Functions take one example at a time (no batch dimension): a batch's
examples can have different map sizes and candidate counts, and one call
per example keeps each function a line-for-line match of its numpy twin.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from openfront_il.features.action_encoder import PORT_SHORE_RADIUS
from openfront_il.features.observation_encoder import (
    _DEFENSE_BONUS_BIT,
    _FALLOUT_BIT,
    _IS_LAND_BIT,
    _PLAYER_ID_MASK,
    _SHORELINE_BIT,
    PLAYER_FEATURES,
    SPATIAL_CHANNELS,
    TERRA_NULLIUS_SMALL_ID,
)

_BIT = {name: 1 << index for index, name in enumerate(SPATIAL_CHANNELS)}


def _channel(packed: Tensor, name: str) -> Tensor:
    return ((packed >> SPATIAL_CHANNELS.index(name)) & 1).bool()


def is_land(terrain: Tensor) -> Tensor:
    """``uint8`` terrain ``[H, W]`` -> ``bool`` land mask."""
    return ((terrain.to(torch.int32) >> _IS_LAND_BIT) & 1).bool()


def terrain_bits(terrain: Tensor) -> Tensor:
    """``observation_encoder._terrain_bits``: ``int32`` ``[H, W]`` with the
    ``is_land`` and ``is_shoreline`` bits."""
    value = terrain.to(torch.int32)
    bits = ((value >> _IS_LAND_BIT) & 1) * _BIT["is_land"]
    return bits | ((value >> _SHORELINE_BIT) & 1) * _BIT["is_shoreline"]


def tile_state_int32(tile_state: Tensor) -> Tensor:
    """The tile state as ``int32``. Workers ship it as ``int16`` (the
    engine's ``uint16`` bits reinterpreted, since torch has no general
    ``uint16``); masking with ``0xFFFF`` undoes the sign extension."""
    return tile_state.to(torch.int32) & 0xFFFF


def spatial_packed(
    tile_state: Tensor,
    terrain: Tensor,
    owner_bits: Tensor,
    unit_tiles: Tensor,
    unit_bits: Tensor,
) -> Tensor:
    """``observation_encoder.encode_spatial_packed``: ``int32`` ``[H, W]``,
    bit N = channel ``SPATIAL_CHANNELS[N]``.

    Args:
        tile_state: ``[H, W]`` ``int32`` (``tile_state_int32``).
        terrain: ``[H, W]`` ``uint8``.
        owner_bits: ``observation_encoder.owner_bits_table``.
        unit_tiles, unit_bits: ``observation_encoder.unit_tile_bits``.
    """
    packed = owner_bits[(tile_state & _PLAYER_ID_MASK).long()]
    packed |= terrain_bits(terrain)
    packed |= ((tile_state >> _FALLOUT_BIT) & 1) * _BIT["has_fallout"]
    packed |= ((tile_state >> _DEFENSE_BONUS_BIT) & 1) * _BIT["has_defense_bonus"]
    flat = packed.view(-1)
    # unit_tile_bits lists each tile once, so this scatter never collides.
    flat[unit_tiles] = flat[unit_tiles] | unit_bits
    return packed


def _within_manhattan(mask: Tensor, radius: int) -> Tensor:
    """``action_encoder._within_manhattan``: ``mask`` grown by ``radius``
    tiles in Manhattan distance, one 4-neighbor step per tile of radius."""
    grown = mask.clone()
    for _ in range(radius):
        step = grown.clone()
        step[1:] |= grown[:-1]
        step[:-1] |= grown[1:]
        step[:, 1:] |= grown[:, :-1]
        step[:, :-1] |= grown[:, 1:]
        grown = step
    return grown


def tile_target_mask(packed: Tensor, rule: str) -> Tensor:
    """``action_encoder.encode_tile_target_mask``, given its rule
    (``action_encoder.tile_target_rule``) rather than the action: ``bool``
    ``[H, W]``. See the numpy version for why each rule is what it is."""
    land = _channel(packed, "is_land")
    mine = _channel(packed, "owned_by_viewer")
    ally = _channel(packed, "owned_by_ally")
    if rule == "spawn":
        owned = mine | ally | _channel(packed, "owned_by_enemy")
        return land & ~owned
    if rule == "boat":
        return land & ~mine & ~ally
    if rule == "water":
        return ~land
    if rule == "not_own":
        return ~mine
    if rule == "port":
        coast = mine & _channel(packed, "is_shoreline")
        return mine & _within_manhattan(coast, PORT_SHORE_RADIUS)
    if rule == "own":
        return mine
    return torch.zeros_like(land)


def _border_edge_counts(owner: Tensor, land: Tensor, viewer_small_id: int) -> Tensor:
    """``observation_encoder._border_edge_counts``: ``int64``
    ``[_PLAYER_ID_MASK + 1]``, 4-neighbor edges from a viewer-owned tile to
    a land tile of each owner."""
    mine = owner == viewer_small_id
    size = _PLAYER_ID_MASK + 1
    counts = torch.zeros(size, dtype=torch.int64, device=owner.device)
    shifts = [
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
    ]
    for source, neighbor in shifts:
        crossing = mine[source] & ~mine[neighbor] & land[neighbor]
        # Filter first (a small device -> host sync for the mask's size):
        # only border edges are counted. Sending every non-crossing edge to
        # a spare bin instead was measured ~7 ms per Europe-size map, all of
        # it millions of atomic adds contending for that one bin.
        counts += torch.bincount(owner[neighbor][crossing], minlength=size)
    return counts


def _land_centroids(owner: Tensor, land: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``observation_encoder._land_centroids``: ``(center_x, center_y,
    land_counts)`` indexed by smallID, ``float64`` / ``float64`` /
    ``int64``.

    Sorts tiles by owner and takes each owner's coordinate sums as a
    difference of ``int64`` prefix sums, rather than ``bincount`` with
    weights: that was measured ~13 ms per Europe-size map, from float64
    atomic adds piling onto the few owners (and the water bin) that hold
    most tiles. The sums are whole numbers, so they're exact either way,
    and dividing them in float64 matches numpy bit for bit."""
    size = _PLAYER_ID_MASK + 1
    width = owner.shape[1]
    device = owner.device
    # Water sorts after every real owner and is never read back.
    keys = torch.where(land, owner, size).reshape(-1)
    sorted_keys, tile_index = torch.sort(keys)
    starts = torch.searchsorted(sorted_keys, torch.arange(size + 1, device=device))
    ends = starts[1:]
    starts = starts[:-1]

    def per_owner_sum(values: Tensor) -> Tensor:
        prefix = torch.cat([values.new_zeros(1), torch.cumsum(values, dim=0)])
        return prefix[ends] - prefix[starts]

    counts = ends - starts
    safe = counts.clamp(min=1).to(torch.float64)
    sum_x = per_owner_sum(tile_index % width).to(torch.float64)
    sum_y = per_owner_sum(tile_index // width).to(torch.float64)
    return sum_x / safe, sum_y / safe, counts


def fill_map_player_features(
    features: Tensor,
    small_ids: Tensor,
    owner: Tensor,
    land: Tensor,
    viewer_small_id: int,
) -> Tensor:
    """``observation_encoder.fill_map_player_features``: returns
    ``features`` (``[N, len(PLAYER_FEATURES)]`` float32, from
    ``player_candidate_scalars``) with the map-derived columns filled in.
    Computed in float64 and rounded once, like the numpy version."""
    column = PLAYER_FEATURES.index
    height, width = owner.shape
    border = _border_edge_counts(owner, land, viewer_small_id)
    center_x, center_y, land_counts = _land_centroids(owner, land)
    has_land = land_counts > 0

    filled = features.to(torch.float64)
    filled[0, column("tiles_owned_log1p")] = torch.log1p(
        land_counts[TERRA_NULLIUS_SMALL_ID].to(torch.float64)
    )
    filled[:, column("shared_border_log1p")] = torch.log1p(border[small_ids].to(torch.float64))
    located = has_land[small_ids] & has_land[viewer_small_id]
    dx = (center_x[small_ids] - center_x[viewer_small_id]) / width
    dy = (center_y[small_ids] - center_y[viewer_small_id]) / height
    zero = torch.zeros_like(dx)
    filled[:, column("centroid_dx")] = torch.where(located, dx, zero)
    filled[:, column("centroid_dy")] = torch.where(located, dy, zero)
    filled[:, column("centroid_distance")] = torch.where(located, torch.hypot(dx, dy), zero)
    return filled.to(torch.float32)


def candidate_cells(
    owner: Tensor,
    land: Tensor,
    viewer_small_id: int,
    candidate_small_ids: Tensor,
    cell_factor: int,
) -> Tensor:
    """``observation_encoder.encode_candidate_cells``: ``int16``
    ``[H // cell_factor, W // cell_factor]``, the candidate index owning
    most of each cell's land, ``-1`` for none. Same sort-based mode as
    ``observation_encoder._row_mode``, so ties break the same way (smallest
    smallID)."""
    height, width = owner.shape
    cell_height, cell_width = height // cell_factor, width // cell_factor
    if cell_height == 0 or cell_width == 0:
        return torch.full((cell_height, cell_width), -1, dtype=torch.int16, device=owner.device)

    ignored = _PLAYER_ID_MASK + 1
    owner = torch.where(~land | (owner == viewer_small_id), ignored, owner)
    rows, columns = cell_height * cell_factor, cell_width * cell_factor
    blocks = (
        owner[:rows, :columns]
        .reshape(cell_height, cell_factor, cell_width, cell_factor)
        .permute(0, 2, 1, 3)
        .reshape(cell_height * cell_width, cell_factor * cell_factor)
    )
    majority = _row_mode(blocks, ignored)

    to_candidate = torch.full((ignored + 1,), -1, dtype=torch.int16, device=owner.device)
    to_candidate[candidate_small_ids] = torch.arange(
        len(candidate_small_ids), dtype=torch.int16, device=owner.device
    )
    return to_candidate[majority].reshape(cell_height, cell_width)


def _row_mode(values: Tensor, ignored: int) -> Tensor:
    """``observation_encoder._row_mode``: the most common value per row,
    skipping ``ignored``; ties go to the smallest value (``argmax`` returns
    the first maximum, as numpy's does)."""
    ordered = values.sort(dim=1).values
    positions = torch.arange(ordered.shape[1], device=values.device).expand_as(ordered)
    run_starts = torch.ones_like(ordered, dtype=torch.bool)
    run_starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    start_index = torch.where(run_starts, positions, 0).cummax(dim=1).values
    run_length = positions - start_index + 1
    run_length[ordered == ignored] = 0
    best = run_length.argmax(dim=1, keepdim=True)
    mode = ordered.gather(1, best)[:, 0]
    return torch.where(run_length.max(dim=1).values == 0, ignored, mode)


@dataclass
class EncodedExample:
    """Everything the model reads for one example that depends on the map."""

    spatial_packed: Tensor  # [H, W] int32
    tile_legal: Tensor  # [H, W] bool
    player_features: Tensor  # [N, len(PLAYER_FEATURES)] float32
    candidate_cells: Tensor  # [H // f, W // f] int16


def encode_example(
    *,
    tile_state: Tensor,
    terrain: Tensor,
    owner_bits: Tensor,
    unit_tiles: Tensor,
    unit_bits: Tensor,
    viewer_small_id: int,
    candidate_small_ids: Tensor,
    player_scalars: Tensor,
    tile_rule: str,
    cell_factor: int,
) -> EncodedExample:
    """Every map-derived input for one example, on ``tile_state``'s device.

    Matches, field for field, what ``ExampleTable.example`` builds with
    numpy: ``spatial_packed`` = ``encode_spatial_packed``, ``tile_legal`` =
    ``encode_tile_target_mask``, ``player_features`` =
    ``encode_player_candidates``'s features, ``candidate_cells`` =
    ``encode_candidate_cells``.

    Args:
        tile_state: ``[H, W]`` ``int16`` or ``int32`` raw tile state.
        terrain: ``[H, W]`` ``uint8`` (``observation_encoder.decode_terrain``).
        owner_bits: ``observation_encoder.owner_bits_table``.
        unit_tiles, unit_bits: ``observation_encoder.unit_tile_bits``.
        candidate_small_ids, player_scalars:
            ``observation_encoder.player_candidate_scalars``.
        tile_rule: ``action_encoder.tile_target_rule``.
        cell_factor: ``SpatialEncoder.downsample_factor``.
    """
    state = tile_state_int32(tile_state)
    owner = (state & _PLAYER_ID_MASK).long()
    land = is_land(terrain)
    packed = spatial_packed(state, terrain, owner_bits, unit_tiles, unit_bits)
    return EncodedExample(
        spatial_packed=packed,
        tile_legal=tile_target_mask(packed, tile_rule),
        player_features=fill_map_player_features(
            player_scalars, candidate_small_ids, owner, land, viewer_small_id
        ),
        candidate_cells=candidate_cells(
            owner, land, viewer_small_id, candidate_small_ids, cell_factor
        ),
    )
