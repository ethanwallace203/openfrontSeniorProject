"""gpu_encoder must match observation_encoder / action_encoder exactly:
the numpy path is the reference (play and evaluation use it), and the
model is trained on gpu_encoder's output."""

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import TypeAdapter

from openfront_il.features import gpu_encoder
from openfront_il.features import observation_encoder as numpy_encoder
from openfront_il.features.action_encoder import (
    ACTION_TYPES,
    TILE_RULES,
    UNIT_TYPES,
    encode_tile_target_mask,
    tile_target_rule,
)
from openfront_il.replay.snapshot_schema import SnapshotHeader, SnapshotLine, TickSnapshot

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "USR3SJiv.snapshots.jsonl"

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
    ),
]


def _fixture() -> tuple[SnapshotHeader, list[TickSnapshot]]:
    adapter: TypeAdapter[SnapshotHeader | TickSnapshot] = TypeAdapter(SnapshotLine)
    lines = [adapter.validate_json(line) for line in FIXTURE.read_text().splitlines() if line]
    header = lines[0]
    assert isinstance(header, SnapshotHeader)
    ticks = [line for line in lines[1:] if isinstance(line, TickSnapshot)]
    return header, ticks


def _cases() -> list[tuple[SnapshotHeader, TickSnapshot, int]]:
    """A spread of ticks, each from a few players' perspectives: every
    human (the imitation targets) plus the largest and smallest other
    living player. Not all of them — the fixture is a full Europe map with
    hundreds of players per tick, and every one would take minutes."""
    header, ticks = _fixture()
    cases = []
    for tick in ticks[:: max(1, len(ticks) // 5)]:
        alive = sorted((p for p in tick.players if p.isAlive), key=lambda p: p.numTilesOwned)
        humans = [p for p in alive if p.clientID is not None]
        others = [p for p in alive if p.clientID is None]
        viewers = {p.smallID for p in humans} | {p.smallID for p in others[:1] + others[-1:]}
        cases += [(header, tick, viewer) for viewer in sorted(viewers)]
    return cases


def _tensor(array: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.array(array)).to(device)


def _encode(
    header: SnapshotHeader, tick: TickSnapshot, viewer: int, device: str, rule: str = "none"
) -> gpu_encoder.EncodedExample:
    state = numpy_encoder.decode_tile_state(header, tick).view(np.int16)
    unit_tiles, unit_bits = numpy_encoder.unit_tile_bits(tick, viewer, header.height, header.width)
    ids, scalars = numpy_encoder.player_candidate_scalars(tick, viewer)
    return gpu_encoder.encode_example(
        tile_state=_tensor(state, device),
        terrain=_tensor(numpy_encoder.decode_terrain(header), device),
        owner_bits=_tensor(numpy_encoder.owner_bits_table(tick, viewer), device),
        unit_tiles=_tensor(unit_tiles, device),
        unit_bits=_tensor(unit_bits, device),
        viewer_small_id=viewer,
        candidate_small_ids=_tensor(ids, device),
        player_scalars=_tensor(scalars, device),
        tile_rule=rule,
        cell_factor=8,
    )


@pytest.mark.parametrize("device", DEVICES)
class TestMatchesNumpy:
    def test_spatial_packed(self, device: str) -> None:
        for header, tick, viewer in _cases():
            expected = numpy_encoder.encode_spatial_packed(header, tick, viewer)
            got = _encode(header, tick, viewer, device).spatial_packed.cpu().numpy()
            np.testing.assert_array_equal(got, expected)

    def test_player_features_bit_for_bit(self, device: str) -> None:
        for header, tick, viewer in _cases():
            _, expected = numpy_encoder.encode_player_candidates(header, tick, viewer)
            got = _encode(header, tick, viewer, device).player_features.cpu().numpy()
            np.testing.assert_array_equal(got, expected)

    def test_candidate_cells(self, device: str) -> None:
        for header, tick, viewer in _cases():
            ids, _ = numpy_encoder.encode_player_candidates(header, tick, viewer)
            expected = numpy_encoder.encode_candidate_cells(header, tick, viewer, ids, 8)
            got = _encode(header, tick, viewer, device).candidate_cells.cpu().numpy()
            np.testing.assert_array_equal(got, expected)

    def test_every_tile_rule(self, device: str) -> None:
        header, tick, viewer = _cases()[-1]
        packed = numpy_encoder.encode_spatial_packed(header, tick, viewer)
        seen = set()
        for action_type in range(len(ACTION_TYPES)):
            for unit_type in range(len(UNIT_TYPES)):
                rule = tile_target_rule(action_type, unit_type)
                if rule in seen:
                    continue
                seen.add(rule)
                expected = encode_tile_target_mask(packed, action_type, unit_type)
                got = gpu_encoder.tile_target_mask(_tensor(packed, device), rule)
                np.testing.assert_array_equal(got.cpu().numpy(), expected, err_msg=rule)
        assert seen == set(TILE_RULES)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mode_breaks_ties_like_numpy(device: str) -> None:
    rng = np.random.default_rng(0)
    ignored = 9
    # Few distinct values per row, so ties and all-ignored rows both occur.
    values = rng.integers(0, 4, size=(500, 8))
    values[rng.random(values.shape) < 0.4] = ignored
    values[:5] = ignored
    expected = numpy_encoder._row_mode(values, ignored)
    got = gpu_encoder._row_mode(_tensor(values, device), ignored)
    np.testing.assert_array_equal(got.cpu().numpy(), expected)


def test_unit_tile_bits_merges_units_on_the_same_tile() -> None:
    """Two channels on one tile must come out as one entry with both bits,
    or the GPU's scatter would keep only one of them."""
    header, ticks = _fixture()
    tick = ticks[-1]
    viewer = next(p.smallID for p in tick.players if p.isAlive)
    unit = tick.units[0] if tick.units else None
    if unit is None:
        pytest.skip("fixture tick has no units")
    stacked = tick.model_copy(
        update={
            "units": [
                unit.model_copy(update={"ownerSmallID": viewer, "type": "City", "x": 1, "y": 2}),
                unit.model_copy(update={"ownerSmallID": viewer, "type": "Warship", "x": 1, "y": 2}),
            ]
        }
    )
    tiles, bits = numpy_encoder.unit_tile_bits(stacked, viewer, header.height, header.width)
    channels = numpy_encoder.SPATIAL_CHANNELS
    assert tiles.tolist() == [2 * header.width + 1]
    assert bits.tolist() == [
        (1 << channels.index("own_city")) | (1 << channels.index("own_warship"))
    ]
