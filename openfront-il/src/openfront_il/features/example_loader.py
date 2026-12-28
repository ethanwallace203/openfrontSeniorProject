"""Reads back (state, action) examples from ``data/processed/*.parquet``,
reconstructing each example's spatial tensor on demand from
``data/snapshots/`` (see ``dataset_builder.py``'s module docstring for why
spatial tensors aren't stored in the parquet files directly).

Framework-agnostic (plain numpy, no torch) so both ``training/``'s
``torch.utils.data.Dataset`` wrapper and ``evaluation/``'s inference loop
build on exactly one implementation of "load processed rows + rebuild
spatial" instead of two duplicated (and potentially drifting) copies. This
is why the logic lives here rather than in `training/` or `evaluation/`
directly — both are allowed to import `features/`, neither is allowed to
import the other (see their READMEs).

**Memory:** snapshot ticks are read from disk on demand, never held in
memory. Construction scans each game's snapshot file once to index where
every tick's line starts (``replay.loader.index_snapshots``); ``example()``
then reads and parses just that one line. Memory is the processed rows
plus a few bytes per tick, independent of snapshot size — loading whole
games instead was measured at ~5x their on-disk size, which a 100-game
dataset (~33GB of snapshots) can't fit. The OS page cache keeps recently
read lines fast, and is shared by every DataLoader worker for free.
"""

from __future__ import annotations

from typing import BinaryIO

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from openfront_il.features.action_encoder import (
    ACTION_TYPES,
    PLAYER_TARGET_ACTION_TYPES,
    TILE_RULES,
    TILE_TARGET_ACTION_TYPES,
    encode_player_target_mask,
    encode_tile_target_mask,
    tile_target_rule,
)
from openfront_il.features.observation_encoder import (
    FLAT_FEATURES,
    decode_terrain,
    decode_tile_state,
    encode_candidate_cells,
    encode_player_candidates,
    encode_spatial_packed,
    owner_bits_table,
    player_candidate_scalars,
    unit_tile_bits,
    unpack_spatial,
)
from openfront_il.replay import loader
from openfront_il.replay.snapshot_schema import TickSnapshot
from openfront_il.utils import paths


class ExampleTable:
    """Loads several games' processed rows plus a byte-offset index into
    each game's snapshot file, so ``example()`` can read back exactly the
    one tick a row needs (see the module docstring).

    Snapshot files are opened lazily, once per process. Reads go through
    ``os.pread``, so a file inherited across a fork is safe to share between
    DataLoader workers; pickling (spawned workers on Windows/macOS) drops
    the open files and each worker reopens its own.
    """

    def __init__(
        self, game_ids: list[str], *, cell_factor: int = 8, packed_spatial: bool = False
    ) -> None:
        """``cell_factor`` must match the model's
        ``SpatialEncoder.downsample_factor`` — it sizes each example's
        ``candidate_cells`` grid to line up with the feature map. The default
        is the default 3-layer encoder's factor (2**3).

        ``packed_spatial``: return ``spatial_packed`` (``encode_spatial_packed``,
        ``(H, W)`` int32) instead of the full ``spatial`` tensor from
        ``example``. (Training uses ``raw_example`` instead, which leaves
        all the full-map work to the GPU.)"""
        self.game_ids = game_ids
        self.cell_factor = cell_factor
        self.packed_spatial = packed_spatial
        tables = [
            pq.read_table(paths.PROCESSED_DIR / f"{game_id}.parquet").to_pandas()
            for game_id in game_ids
        ]
        self.rows: pd.DataFrame = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

        self._indexes = {game_id: loader.index_snapshots(game_id) for game_id in game_ids}
        self._game_positions = {game_id: position for position, game_id in enumerate(game_ids)}
        self._files: dict[str, BinaryIO] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def map_shape(self, game_id: str) -> tuple[int, int]:
        """``(height, width)`` of a game's map — every example from that
        game has a spatial tensor of exactly this size."""
        header = self._indexes[game_id].header
        return header.height, header.width

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_files"] = {}  # open files don't pickle; reopened lazily
        return state

    def close(self) -> None:
        """Closes any snapshot files this process opened. Safe to call more
        than once; garbage collection calls it too, as a fallback."""
        for file in self._files.values():
            file.close()
        self._files.clear()

    def __del__(self) -> None:
        # getattr: __init__ may have failed before _files existed.
        if getattr(self, "_files", None):
            self.close()

    def _tick(self, game_id: str, tick: int) -> TickSnapshot:
        file = self._files.get(game_id)
        if file is None:
            file = paths.snapshot_path(game_id).open("rb", buffering=0)
            self._files[game_id] = file
        offset, length = self._indexes[game_id].tick_lines[tick]
        return loader.read_tick(file, offset, length)

    def example(self, index: int) -> dict[str, np.ndarray | np.int64]:
        """Returns one example as plain numpy arrays:

        - ``spatial`` ``[C, H, W]`` uint8 — or, with ``packed_spatial``,
          ``spatial_packed`` ``[H, W]`` int32 (see ``encode_spatial_packed``).
          ``flat`` ``[F]``, ``action_type`` and
          ``unit_type`` (0-d int64), ``legality_mask`` ``[len(ACTION_TYPES)]``.
        - ``target_x`` / ``target_y`` (0-d int64): the tile argument, or
          ``-1`` when this row's action type takes no tile (or its tile
          couldn't be decoded). ``tile_legal`` ``[H, W]`` bool.
        - ``candidate_cells`` ``[H // cell_factor, W // cell_factor]`` int16:
          which candidate owns each feature-map cell, ``-1`` for none (see
          ``observation_encoder.encode_candidate_cells``).
        - ``player_features`` ``[N, P]``, ``player_legal`` ``[N]`` bool,
          and ``target_player`` (0-d int64): the index of the target among
          those ``N`` candidates, or ``-1`` when this row's action type
          takes no player (or the target isn't a candidate, e.g. a player
          who died during the snapshot window).
        - ``amount_bucket`` (0-d int64): the ``AMOUNT_BUCKET_EDGES`` bucket
          of this row's troop/gold amount, or ``-1`` when it takes none.
        """
        row = self.rows.iloc[index]
        game_id = row["game_id"]
        header = self._indexes[game_id].header
        tick = self._tick(game_id, int(row["tick"]))
        small_id = int(row["small_id"])
        action_type = int(row["action_type"])
        unit_type = int(row["unit_type"])

        # The tile mask reads its few channels straight from either form.
        packed = encode_spatial_packed(header, tick, viewer_small_id=small_id)
        spatial_entry = (
            {"spatial_packed": packed}
            if self.packed_spatial
            else {"spatial": unpack_spatial(packed)}
        )
        candidate_ids, player_features = encode_player_candidates(header, tick, small_id)
        candidate_cells = encode_candidate_cells(
            header, tick, small_id, candidate_ids, self.cell_factor
        )
        return {
            **spatial_entry,
            **self._labels(row, tick, candidate_ids),
            "tile_legal": encode_tile_target_mask(packed, action_type, unit_type),
            "player_features": player_features,
            "candidate_cells": candidate_cells,
        }

    def game_index(self, game_id: str) -> int:
        """``game_id``'s position in ``game_ids`` — what ``raw_example``
        reports as ``game_index``."""
        return self._game_positions[game_id]

    def terrain(self, game_index: int) -> np.ndarray:
        """``(H, W)`` ``uint8`` terrain of ``game_ids[game_index]``. It never
        changes tick to tick, so ``raw_example`` leaves it out and the
        trainer decodes it once per game."""
        # .copy(): writable, for torch.from_numpy (see raw_example).
        return decode_terrain(self._indexes[self.game_ids[game_index]].header).copy()

    def raw_example(self, index: int) -> dict[str, np.ndarray | np.int64]:
        """``example`` with only the CPU-bound work done: everything that
        needs the whole tile map is left for ``gpu_encoder.encode_example``
        (see that module's docstring for the measurements behind the split).

        Same labels as ``example`` (``flat``, ``action_type``,
        ``unit_type``, ``legality_mask``, ``target_x``/``target_y``,
        ``player_legal``, ``target_player``, ``amount_bucket``), plus:

        - ``tile_state`` ``[H, W]`` int16: the raw tile state (the engine's
          uint16 bits reinterpreted; ``gpu_encoder.tile_state_int32`` undoes
          it). Half the size of the packed int32 spatial.
        - ``game_index`` (0-d int64): ``terrain(game_index)`` is this
          example's terrain.
        - ``viewer_small_id`` (0-d int64), ``tile_rule`` (0-d int64, an
          index into ``action_encoder.TILE_RULES``).
        - ``owner_bits`` ``[4096]`` int32, ``unit_tiles`` ``[K]`` int64,
          ``unit_bits`` ``[K]`` int32: ``observation_encoder.owner_bits_table``
          and ``unit_tile_bits``.
        - ``candidate_ids`` ``[N]`` int64 and ``player_scalars`` ``[N, P]``
          float32: ``player_candidate_scalars`` (map-derived columns 0).
        """
        row = self.rows.iloc[index]
        game_id = row["game_id"]
        header = self._indexes[game_id].header
        tick = self._tick(game_id, int(row["tick"]))
        small_id = int(row["small_id"])
        action_type = int(row["action_type"])
        unit_type = int(row["unit_type"])

        # .copy(): frombuffer's array is read-only, which torch.from_numpy
        # warns about.
        tile_state = decode_tile_state(header, tick).view(np.int16).copy()
        unit_tiles, unit_bits = unit_tile_bits(tick, small_id, header.height, header.width)
        candidate_ids, player_scalars = player_candidate_scalars(tick, small_id)
        return {
            **self._labels(row, tick, candidate_ids),
            "tile_state": tile_state,
            "game_index": np.int64(self.game_index(game_id)),
            "viewer_small_id": np.int64(small_id),
            "tile_rule": np.int64(TILE_RULES.index(tile_target_rule(action_type, unit_type))),
            "owner_bits": owner_bits_table(tick, small_id),
            "unit_tiles": unit_tiles,
            "unit_bits": unit_bits,
            "candidate_ids": candidate_ids,
            "player_scalars": player_scalars,
        }

    def _labels(
        self, row: pd.Series, tick: TickSnapshot, candidate_ids: np.ndarray
    ) -> dict[str, np.ndarray | np.int64]:
        """The fields ``example`` and ``raw_example`` share: flat features,
        the action labels, and the legality masks that need no tile map."""
        action_type = int(row["action_type"])
        action_name = ACTION_TYPES[action_type]

        target_x = target_y = -1
        if action_name in TILE_TARGET_ACTION_TYPES and not (
            pd.isna(row["target_x"]) or pd.isna(row["target_y"])
        ):
            target_x, target_y = int(row["target_x"]), int(row["target_y"])

        target_player = -1
        if action_name in PLAYER_TARGET_ACTION_TYPES and not pd.isna(row["target_player_small_id"]):
            matches = np.flatnonzero(candidate_ids == int(row["target_player_small_id"]))
            if len(matches) > 0:
                target_player = int(matches[0])

        # A parquet written before the amount head existed has no such
        # column; treat that as "no label" rather than failing.
        raw_bucket = row.get("amount_bucket", -1)
        amount_bucket = -1 if pd.isna(raw_bucket) else int(raw_bucket)

        return {
            "flat": row[FLAT_FEATURES].to_numpy(dtype=np.float32),
            "action_type": np.int64(action_type),
            "unit_type": np.int64(int(row["unit_type"])),
            "legality_mask": np.asarray(row["legality_mask"], dtype=bool),
            "target_x": np.int64(target_x),
            "target_y": np.int64(target_y),
            "player_legal": encode_player_target_mask(
                tick.legal[row["client_id"]], candidate_ids, action_type
            ),
            "target_player": np.int64(target_player),
            "amount_bucket": np.int64(amount_bucket),
        }
