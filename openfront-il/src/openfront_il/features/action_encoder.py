"""Pure functions: engine action -> multi-head discrete action label(s) +
legality masks.

See ``docs/imitation_learning_plan.md`` Section 2 for the full taxonomy
design. Tile and player targets are stored raw here (``target_x``/
``target_y``, ``target_player_small_id``), not one-hot encoded: a
fixed-size classifier over every tile or over a per-game player roster
isn't tractable. Instead they're consumed by ``PolicyNetwork``'s
pointer-style ``tile_target`` / ``target_player`` heads, which score a
variable number of cells / candidates — training converts the raw fields
to a cell index / candidate index at load time.

Which action types take which argument is defined once, here, by
``TILE_TARGET_ACTION_TYPES`` / ``PLAYER_TARGET_ACTION_TYPES``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openfront_il.features.observation_encoder import TERRA_NULLIUS_SMALL_ID, spatial_channel
from openfront_il.replay.snapshot_schema import LegalityMask

# The modeled action_type head. "noop" is not a real intent type — it's
# assigned by dataset_builder.py when a player issues no intent in a
# snapshot window. See docs/imitation_learning_plan.md Section 2 for which
# real intent types were deliberately excluded from this list.
ACTION_TYPES = [
    "noop",
    "spawn",
    "attack",
    "boat",
    "build_unit",
    "upgrade_structure",
    "move_warship",
    "cancel_boat",
    "cancel_attack",
    "delete_unit",
    "allianceRequest",
    "allianceReject",
    "allianceExtension",
    "breakAlliance",
    "donate_gold",
    "donate_troops",
    "embargo",
    "embargo_all",
    "targetPlayer",
]
_ACTION_TYPE_INDEX = {name: index for index, name in enumerate(ACTION_TYPES)}

# The secondary unit_type head, used only when action_type is build_unit or
# upgrade_structure. Values match the engine's UnitType enum's *string*
# values exactly (Game.ts), not its enum key names.
UNIT_TYPES = [
    "none",
    "Transport",
    "Warship",
    "Shell",
    "SAMMissile",
    "Port",
    "Atom Bomb",
    "Hydrogen Bomb",
    "Trade Ship",
    "Missile Silo",
    "Defense Post",
    "SAM Launcher",
    "City",
    "MIRV",
    "MIRV Warhead",
    "Train",
    "Factory",
]
_UNIT_TYPE_INDEX = {name: index for index, name in enumerate(UNIT_TYPES)}

# Action types whose intent carries a TileRef the tile_target head
# predicts (spawn/build_unit/move_warship: `tile`; boat: `dst`).
TILE_TARGET_ACTION_TYPES = frozenset({"spawn", "boat", "build_unit", "move_warship"})

# Action types whose intent names a player the target_player head
# predicts. `attack` with a null targetID means "expand into unowned
# land" and is labeled as targeting terra nullius, not skipped.
PLAYER_TARGET_ACTION_TYPES = frozenset(
    {
        "attack",
        "allianceRequest",
        "allianceReject",
        "allianceExtension",
        "breakAlliance",
        "donate_gold",
        "donate_troops",
        "embargo",
        "targetPlayer",
    }
)

# build_unit's `tile` is the nuke's *target* for these, so it's any tile
# but the builder's own — not their territory like other structures.
_NUKE_UNIT_TYPES = frozenset({"Atom Bomb", "Hydrogen Bomb", "MIRV"})

# How far (Manhattan tiles) the engine searches from a Port click for a
# shore tile the builder owns — Config.radiusPortSpawn() in the engine.
PORT_SHORE_RADIUS = 20

# Action types whose intent carries an amount the `amount` head predicts:
# troops for attack/boat/donate_troops, gold for donate_gold.
AMOUNT_ACTION_TYPES = frozenset({"attack", "boat", "donate_troops", "donate_gold"})

# The amount head predicts a *fraction* of what the viewer has (troops, or
# gold for donate_gold), not a raw count — raw counts range over five
# orders of magnitude across a game and don't transfer between games, a
# fraction does. Buckets are narrow around the 20-30% peak and wide in the
# tail because that's where real players are: measured over ~4,700 attacks
# and boats, the median is 0.245 and 57% of attacks fall in 0.20-0.30 (the
# in-game attack-ratio slider's default region).
#
# AMOUNT_BUCKET_EDGES are the upper edges of every bucket but the last;
# fraction f falls in bucket searchsorted(EDGES, f, side="right"), so the
# last bucket is "≥ 0.75" — including fractions above 1.0, which happen
# (~5%) because troops change within the snapshot window.
AMOUNT_BUCKET_EDGES = (0.05, 0.10, 0.15, 0.20, 0.23, 0.26, 0.30, 0.40, 0.50, 0.75)
# The fraction each bucket decodes back to at inference: the bucket's
# midpoint, and 1.0 ("everything") for the open-ended top bucket.
AMOUNT_BUCKET_VALUES = (0.025, 0.075, 0.125, 0.175, 0.215, 0.245, 0.28, 0.35, 0.45, 0.625, 1.0)
assert len(AMOUNT_BUCKET_VALUES) == len(AMOUNT_BUCKET_EDGES) + 1

# Real intent types excluded from the modeled action space entirely (see
# docs/imitation_learning_plan.md Section 2). An intent of one of these
# types should be skipped by dataset_builder.py, not encoded as noop.
UNMODELED_INTENT_TYPES = frozenset(
    {
        "emoji",
        "quick_chat",
        "mark_disconnected",
        "kick_player",
        "toggle_pause",
        "update_game_config",
        "toggle_game_start_timer",
    }
)


@dataclass(frozen=True)
class EncodedAction:
    """One (multi-head) encoded action label. `target_x`/`target_y`/
    `target_player_small_id`/`amount` are raw, not one-hot encoded — see
    this module's docstring for why."""

    action_type: int
    unit_type: int
    target_x: int | None = None
    target_y: int | None = None
    target_player_small_id: int | None = None
    amount: float | None = None


NOOP_ACTION = EncodedAction(
    action_type=_ACTION_TYPE_INDEX["noop"], unit_type=_UNIT_TYPE_INDEX["none"]
)


def _amount_basis(action_name: str, viewer_troops: float, viewer_gold: float) -> float:
    """What an amount is a fraction of: gold for donate_gold, else troops."""
    return viewer_gold if action_name == "donate_gold" else viewer_troops


def encode_amount_bucket(
    action_type: int, amount: float | None, *, viewer_troops: float, viewer_gold: float
) -> int:
    """The ``amount`` head's label: which ``AMOUNT_BUCKET_EDGES`` bucket
    ``amount`` falls in, as a fraction of what the viewer had. ``-1`` (no
    label) when the action type takes no amount, the intent didn't carry
    one, or the viewer had nothing to take a fraction of."""
    action_name = ACTION_TYPES[action_type]
    if action_name not in AMOUNT_ACTION_TYPES or amount is None:
        return -1
    basis = _amount_basis(action_name, viewer_troops, viewer_gold)
    if basis <= 0:
        return -1
    return int(np.searchsorted(AMOUNT_BUCKET_EDGES, amount / basis, side="right"))


def decode_amount_bucket(
    action_type: int, bucket: int, *, viewer_troops: float, viewer_gold: float
) -> float:
    """Inverse of ``encode_amount_bucket`` for inference: the absolute
    troops (or gold) to put in the intent."""
    action_name = ACTION_TYPES[action_type]
    return AMOUNT_BUCKET_VALUES[bucket] * _amount_basis(action_name, viewer_troops, viewer_gold)


def _as_float(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def _resolve_player(player_id: object, small_id_by_player_id: dict[str, int]) -> int | None:
    if not isinstance(player_id, str):
        return None
    return small_id_by_player_id.get(player_id)


def _tile_xy(tile_ref: object, map_width: int) -> tuple[int | None, int | None]:
    """Engine TileRef -> ``(x, y)``, matching ``GameMap.x()``/``y()``
    (``ref = y * width + x``)."""
    if not isinstance(tile_ref, int) or isinstance(tile_ref, bool) or tile_ref < 0:
        return None, None
    return tile_ref % map_width, tile_ref // map_width


def encode_action(
    intent: dict[str, object] | None, *, small_id_by_player_id: dict[str, int], map_width: int
) -> EncodedAction | None:
    """Encodes one raw intent into an `EncodedAction`.

    Args:
        intent: a raw ``StampedIntent`` dict (see
            ``replay/snapshot_schema.py``), or ``None`` to encode the
            "no action taken this window" case.
        small_id_by_player_id: resolves a target field (``targetID``,
            ``recipient``, ``target``, ``requestor``) to the engine's
            smallID, which is what this project's tensors are keyed by
            everywhere else. Those fields hold engine **PlayerIDs**, not
            clientIDs — the two differ even for humans, and nations/tribes
            have no clientID at all. Build this from a
            ``TickSnapshot.players`` list:
            ``{p.id: p.smallID for p in tick.players}``.
        map_width: the game's ``SnapshotHeader.width``, needed to decode a
            TileRef into ``(target_x, target_y)``.

    Returns:
        ``None`` if the intent's type is in `UNMODELED_INTENT_TYPES` or
        unrecognized (the caller should skip this intent entirely, not
        treat it as noop); `NOOP_ACTION` if `intent` is `None`; otherwise
        the encoded action.
    """
    if intent is None:
        return NOOP_ACTION

    intent_type = intent.get("type")
    if intent_type in UNMODELED_INTENT_TYPES or intent_type not in _ACTION_TYPE_INDEX:
        return None
    assert isinstance(intent_type, str)  # narrowed by the `in _ACTION_TYPE_INDEX` check above

    unit_type = _UNIT_TYPE_INDEX["none"]
    target_player: int | None = None
    target_x: int | None = None
    target_y: int | None = None
    amount: float | None = None

    if intent_type in ("build_unit", "upgrade_structure"):
        unit_name = intent.get("unit")
        if isinstance(unit_name, str) and unit_name in _UNIT_TYPE_INDEX:
            unit_type = _UNIT_TYPE_INDEX[unit_name]

    if intent_type in TILE_TARGET_ACTION_TYPES:
        tile_field = "dst" if intent_type == "boat" else "tile"
        target_x, target_y = _tile_xy(intent.get(tile_field), map_width)

    if intent_type == "attack":
        target_id = intent.get("targetID")
        target_player = (
            TERRA_NULLIUS_SMALL_ID
            if target_id is None
            else _resolve_player(target_id, small_id_by_player_id)
        )
        amount = _as_float(intent.get("troops"))
    elif intent_type == "boat":
        amount = _as_float(intent.get("troops"))
    elif intent_type == "donate_gold":
        target_player = _resolve_player(intent.get("recipient"), small_id_by_player_id)
        amount = _as_float(intent.get("gold"))
    elif intent_type == "donate_troops":
        target_player = _resolve_player(intent.get("recipient"), small_id_by_player_id)
        amount = _as_float(intent.get("troops"))
    elif intent_type in ("allianceRequest", "allianceExtension", "breakAlliance"):
        target_player = _resolve_player(intent.get("recipient"), small_id_by_player_id)
    elif intent_type == "allianceReject":
        target_player = _resolve_player(intent.get("requestor"), small_id_by_player_id)
    elif intent_type == "embargo":
        target_player = _resolve_player(intent.get("targetID"), small_id_by_player_id)
    elif intent_type == "targetPlayer":
        target_player = _resolve_player(intent.get("target"), small_id_by_player_id)

    return EncodedAction(
        action_type=_ACTION_TYPE_INDEX[intent_type],
        unit_type=unit_type,
        target_x=target_x,
        target_y=target_y,
        target_player_small_id=target_player,
        amount=amount,
    )


def encode_legality_mask(
    legality: LegalityMask, *, spawn_phase: bool, viewer_num_tiles_owned: int
) -> np.ndarray:
    """Derives an `action_type`-level legality mask
    (``(len(ACTION_TYPES),)`` bool array) from a snapshot's coarse
    `LegalityMask`, plus the two spawn-eligibility facts `LegalityMask`
    itself doesn't carry.

    See ``docs/imitation_learning_plan.md`` Section 2 for exactly which
    action types have a real backing signal versus defaulting to legal —
    "legal" for an unbacked type means "uninformative," not "confirmed
    legal."
    """
    mask = np.ones(len(ACTION_TYPES), dtype=bool)

    def set_legal(name: str, value: bool) -> None:
        mask[_ACTION_TYPE_INDEX[name]] = value

    set_legal("spawn", spawn_phase and viewer_num_tiles_owned == 0)
    set_legal("attack", bool(legality.attackablePlayerSmallIDs) or legality.canExpand)
    set_legal("boat", bool(legality.attackablePlayerSmallIDs) or legality.canExpand)
    set_legal("build_unit", bool(legality.buildableUnitTypes))
    set_legal("upgrade_structure", bool(legality.buildableUnitTypes))
    set_legal("allianceRequest", bool(legality.allianceRequestablePlayerSmallIDs))
    set_legal("allianceReject", bool(legality.allianceAcceptablePlayerSmallIDs))
    set_legal("breakAlliance", bool(legality.breakableAlliancePlayerSmallIDs))
    set_legal("donate_gold", bool(legality.donatableGoldPlayerSmallIDs))
    set_legal("donate_troops", bool(legality.donatableTroopsPlayerSmallIDs))
    set_legal("embargo", bool(legality.embargoablePlayerSmallIDs))
    set_legal("embargo_all", legality.canEmbargoAll)
    set_legal("targetPlayer", bool(legality.targetablePlayerSmallIDs))
    set_legal("delete_unit", legality.canDeleteUnit)
    # noop, allianceExtension, move_warship, cancel_boat, cancel_attack:
    # no tracked signal in LegalityMask, left at the default (legal).
    return mask


# Which tiles each tile-target action may click, by rule name — see
# encode_tile_target_mask for what each one means. tile_target_rule picks
# the rule; the numpy mask here and gpu_encoder.tile_target_mask both
# switch on it, so the two can't disagree about which rule applies.
TILE_RULES = ("none", "spawn", "boat", "water", "not_own", "port", "own")


def tile_target_rule(action_type: int, unit_type: int) -> str:
    """The ``TILE_RULES`` entry for ``action_type`` (with ``unit_type``
    for ``build_unit``); ``"none"`` for an action that takes no tile."""
    name = ACTION_TYPES[action_type]
    if name in ("spawn", "boat"):
        return name
    if name == "move_warship":
        return "water"
    if name == "build_unit":
        unit_name = UNIT_TYPES[unit_type]
        if unit_name in _NUKE_UNIT_TYPES:
            return "not_own"
        if unit_name == "Warship":
            return "water"
        if unit_name == "Port":
            return "port"
        return "own"
    return "none"


def has_tile_target(spatial: np.ndarray, action_type: int, unit_type: int) -> bool:
    """Exactly ``encode_tile_target_mask(spatial, action_type, unit_type).any()``,
    without building the mask — for callers that only ask whether an action
    has anywhere to go (play-time legality runs this every step).

    The Port rule is the one that matters: its mask grows your coast by
    ``PORT_SHORE_RADIUS`` tiles (20 full-map passes), but it's non-empty
    exactly when you own a shore tile — that tile is your own territory
    within radius 0 of your own coast."""
    rule = tile_target_rule(action_type, unit_type)
    if rule == "none":
        return False
    if rule == "port":
        mine = spatial_channel(spatial, "owned_by_viewer")
        return bool((mine & spatial_channel(spatial, "is_shoreline")).any())
    return bool(encode_tile_target_mask(spatial, action_type, unit_type).any())


def encode_tile_target_mask(spatial: np.ndarray, action_type: int, unit_type: int) -> np.ndarray:
    """``(H, W)`` bool mask of tiles that are plausible targets for
    ``action_type`` (with ``unit_type`` for ``build_unit``), derived from
    a spatial observation — full ``encode_spatial()`` ``(C, H, W)`` or
    packed ``encode_spatial_packed()`` ``(H, W)``; only the handful of
    channels a rule needs are read. All ``False`` for an action type not in
    ``TILE_TARGET_ACTION_TYPES``.

    Each rule mirrors what the engine does with the clicked tile (see the
    per-branch comments): spawn on unowned land; build on your own
    territory (Port: within ``PORT_SHORE_RADIUS`` of your own coast;
    nukes: anywhere but your own territory; Warship: water); boat to land
    owned by neither you nor an ally; warships to water. Still a necessary
    condition, not the full rule — no build-spacing, silo-range or
    water-connectivity checks.
    Training still never masks out the true label (see
    ``training/bc_trainer.py``'s ``masked_cross_entropy``), so a rule
    that's too strict costs probability mass, never a ``NaN``.
    """
    is_land = spatial_channel(spatial, "is_land")
    mine = spatial_channel(spatial, "owned_by_viewer")
    ally = spatial_channel(spatial, "owned_by_ally")
    is_owned: np.ndarray = mine | ally | spatial_channel(spatial, "owned_by_enemy")
    rule = tile_target_rule(action_type, unit_type)

    if rule == "spawn":
        return np.asarray(is_land & ~is_owned)
    if rule == "boat":
        # The engine lands on the clicked tile's *owner's* nearest reachable
        # shore (TransportShipUtils.targetTransportTile), so the click can
        # be anywhere inland in their territory — not only on the coast.
        # Allies are excluded: the boat would be refused (canAttackPlayer).
        return np.asarray(is_land & ~mine & ~ally)
    if rule == "water":
        # move_warship, or building a Warship.
        return np.asarray(~is_land)
    if rule == "not_own":
        # A nuke's tile is its target: anywhere but your own territory.
        return np.asarray(~mine)
    if rule == "port":
        # The engine searches PORT_SHORE_RADIUS (Manhattan) around the
        # click for a shore tile you own (PlayerImpl.portSpawn), so only
        # your territory within reach of your own coast can work.
        return np.asarray(
            mine
            & _within_manhattan(mine & spatial_channel(spatial, "is_shoreline"), PORT_SHORE_RADIUS)
        )
    if rule == "own":
        return mine
    return np.zeros_like(is_land)


def _within_manhattan(mask: np.ndarray, radius: int) -> np.ndarray:
    """``mask`` grown by ``radius`` tiles in Manhattan distance: one
    4-neighbor dilation step per tile of radius. No scipy dependency, and a
    few milliseconds even on a 1000x1000 map."""
    grown = mask.copy()
    for _ in range(radius):
        if grown.all():
            break
        step = grown.copy()
        step[1:] |= grown[:-1]
        step[:-1] |= grown[1:]
        step[:, 1:] |= grown[:, :-1]
        step[:, :-1] |= grown[:, 1:]
        grown = step
    return grown


def encode_player_target_mask(
    legality: LegalityMask, candidate_small_ids: np.ndarray, action_type: int
) -> np.ndarray:
    """``(N,)`` bool mask over ``observation_encoder.encode_player_candidates``'
    candidates: which are legal targets for ``action_type``, per
    ``legality``'s per-action player lists. All ``False`` for an action
    type not in ``PLAYER_TARGET_ACTION_TYPES``.

    Terra nullius is only ever a legal target for ``attack`` (and only
    when ``legality.canExpand``). ``allianceExtension`` has no tracked
    signal, so every real player defaults to legal for it — "legal" there
    means "uninformative," as in ``encode_legality_mask``.
    """
    name = ACTION_TYPES[action_type]
    is_player: np.ndarray = np.asarray(candidate_small_ids != TERRA_NULLIUS_SMALL_ID)
    legal_lists = {
        "attack": legality.attackablePlayerSmallIDs,
        "allianceRequest": legality.allianceRequestablePlayerSmallIDs,
        "allianceReject": legality.allianceAcceptablePlayerSmallIDs,
        "breakAlliance": legality.breakableAlliancePlayerSmallIDs,
        "donate_gold": legality.donatableGoldPlayerSmallIDs,
        "donate_troops": legality.donatableTroopsPlayerSmallIDs,
        "embargo": legality.embargoablePlayerSmallIDs,
        "targetPlayer": legality.targetablePlayerSmallIDs,
    }

    if name == "allianceExtension":
        return is_player
    if name not in legal_lists:
        return np.zeros(len(candidate_small_ids), dtype=bool)
    mask: np.ndarray = np.isin(candidate_small_ids, legal_lists[name]) & is_player
    if name == "attack" and legality.canExpand:
        mask |= ~is_player
    return mask
