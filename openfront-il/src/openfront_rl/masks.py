"""RL training's own action masks, on top of the legality rules the
imitation model was trained with (openfront_il/agent/play.py).

Used by RL_train.py's rollouts and, through ``RLMaskedAgent``, by
scripts/06_play_live.py --rl-masks, so a checkpoint played locally follows
the same rules it trains under. A mask doesn't unlearn a habit, only blocks
it: a masked action is never sampled, so PPO never pushes its probability
down. Played without these masks, an RL checkpoint still shows the
imitation model's habits (defense-post spam, troop donations, ...).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from openfront_il.agent.play import PolicyAgent
from openfront_il.features.action_encoder import (
    ACTION_TYPES,
    AMOUNT_BUCKET_VALUES,
    UNIT_TYPES,
)
from openfront_il.features.observation_encoder import decode_terrain, spatial_channel
from openfront_rl.env import _IS_LAND_BIT, LAND_CUTOFF, RESERVE, defense_posts_allowed

DEFENSE_POST = UNIT_TYPES.index("Defense Post")
ATTACK = ACTION_TYPES.index("attack")
BOAT = ACTION_TYPES.index("boat")
_SENDS = (ATTACK, BOAT)
_BUCKET_SHARES = np.asarray(AMOUNT_BUCKET_VALUES)
DONATE_TROOPS = ACTION_TYPES.index("donate_troops")
DONATE_GOLD = ACTION_TYPES.index("donate_gold")
_ALLIANCE_ASKS = frozenset(
    ACTION_TYPES.index(name) for name in ("allianceRequest", "allianceExtension")
)

# Outer blast radius in tiles (Config.ts nukeMagnitudes). MIRV: one
# warhead's, around the target; its warheads land all over the target
# player's land, so this only keeps it off targets right on the border.
NUKE_BLAST_RADIUS = {"Atom Bomb": 30, "Hydrogen Bomb": 100, "MIRV": 18}


def _without(mask: np.ndarray, index: int) -> np.ndarray:
    limited = mask.copy()
    limited[index] = False
    return limited


def limit_defense_posts(unit_mask: np.ndarray, tick, me, land_tiles: int | None) -> np.ndarray:
    """``unit_mask`` with Defense Post taken out once the agent owns its
    allowance (env.defense_posts_allowed; posts under construction count).
    Unchanged when ``land_tiles`` is unknown. Measured: charged -1 per post
    instead, 88-122 posts a game."""
    if not land_tiles or not unit_mask[DEFENSE_POST]:
        return unit_mask
    posts = sum(1 for u in tick.units
                if u.ownerSmallID == me.smallID and u.type == "Defense Post")
    if posts < defense_posts_allowed(me.numTilesOwned, land_tiles):
        return unit_mask
    return _without(unit_mask, DEFENSE_POST)


def near_friendly_land(spatial: np.ndarray, radius: int) -> np.ndarray:
    """``(H, W)`` bool: tiles within ``radius`` (a square, so a little more
    than the round blast) of land the agent or an ally owns."""
    friendly = spatial_channel(spatial, "owned_by_viewer") | spatial_channel(
        spatial, "owned_by_ally"
    )
    height, width = friendly.shape
    total = np.zeros((height + 1, width + 1), dtype=np.int64)
    total[1:, 1:] = friendly.cumsum(0).cumsum(1)  # summed-area table
    ys, xs = np.arange(height), np.arange(width)
    y0, y1 = np.clip(ys - radius, 0, height), np.clip(ys + radius + 1, 0, height)
    x0, x1 = np.clip(xs - radius, 0, width), np.clip(xs + radius + 1, 0, width)
    box = (total[np.ix_(y1, x1)] - total[np.ix_(y0, x1)]
           - total[np.ix_(y1, x0)] + total[np.ix_(y0, x0)])
    return box > 0


def no_friendly_fire(tile_mask: np.ndarray, spatial: np.ndarray, unit: str | None) -> np.ndarray:
    """``tile_mask`` without nuke targets whose blast would reach the
    agent's or an ally's land (an ally nuked breaks the alliance).
    Unchanged for anything that isn't a nuke. Measured: its nukes were
    landing on its own territory."""
    radius = NUKE_BLAST_RADIUS.get(unit or "")
    if radius is None:
        return tile_mask
    return tile_mask & ~near_friendly_land(spatial, radius)


def no_boats_when_drained(action_mask: np.ndarray, me) -> np.ndarray:
    """``action_mask`` without boats while the army is below the reserve
    line (env.RESERVE of the engine's max troops). Measured at Medium with
    one nation: 246-347 boats in 671-940 decisions, the army averaging
    13-17% of max, and the nation walking over it. Unchanged when the
    engine's max isn't known."""
    max_troops = getattr(me, "maxTroops", None)
    if not max_troops or not action_mask[BOAT] or me.troops >= RESERVE * max_troops:
        return action_mask
    return _without(action_mask, BOAT)


def no_donations(action_mask: np.ndarray) -> np.ndarray:
    """``action_mask`` without donate_troops or donate_gold: what's given
    away is thrown out (measured: up to 56 troop donations a game, while
    losing; gold vanishing mid-game in replays)."""
    if not action_mask[DONATE_TROOPS] and not action_mask[DONATE_GOLD]:
        return action_mask
    limited = _without(action_mask, DONATE_TROOPS)
    limited[DONATE_GOLD] = False
    return limited


def no_tribe_alliances(player_mask: np.ndarray, action: int, candidate_ids, tick) -> np.ndarray:
    """``player_mask`` with tribes (bots) taken out for alliance requests and
    extensions: an alliance with a tribe only stops the agent taking its
    land. Unchanged for every other action."""
    if action not in _ALLIANCE_ASKS:
        return player_mask
    tribes = [p.smallID for p in tick.players if p.type == "BOT"]
    return player_mask & ~np.isin(candidate_ids, tribes)


def no_alliance_with_last_rival(action_mask: np.ndarray, tick, me) -> np.ndarray:
    """``action_mask`` without allianceRequest or allianceExtension (asking,
    accepting, renewing) once only one other player is alive: an alliance
    is for coordinating against someone else, and with no one else it can
    only end the game in a stalemate. Its current alliance then runs out
    (5 minutes) without a betrayal, and it can attack. Measured at Medium
    with one nation: allied with the nation after the tribes died, 185-186
    extensions a game and every chance to win stalled at the step cap."""
    if not any(action_mask[i] for i in _ALLIANCE_ASKS):
        return action_mask
    rivals = sum(1 for p in tick.players if p.isAlive and p.smallID != me.smallID)
    if rivals != 1:
        return action_mask
    limited = action_mask.copy()
    limited[list(_ALLIANCE_ASKS)] = False
    return limited


def land_grab_over(tick, land_tiles: int | None) -> bool:
    """Whether at most LAND_CUTOFF of the map's land is unowned (env's
    phase 2 line). False when ``land_tiles`` is unknown."""
    if not land_tiles:
        return False
    owned = sum(p.numTilesOwned for p in tick.players)
    return max(0, land_tiles - owned) <= LAND_CUTOFF * land_tiles


def reserve_amounts(me) -> np.ndarray:
    """Bool per amount bucket: whether sending that share of the army
    leaves at least RESERVE of the engine's max troops at home. All True
    when the max isn't known."""
    max_troops = getattr(me, "maxTroops", None)
    if not max_troops:
        return np.ones(len(_BUCKET_SHARES), dtype=bool)
    left = float(me.troops) * (1.0 - _BUCKET_SHARES)
    return left >= RESERVE * float(max_troops)


def keep_reserve_actions(action_mask: np.ndarray, tick, me, land_tiles: int | None
                         ) -> np.ndarray:
    """``action_mask`` without attack and boat when, once the land grab is
    over, no amount would leave the reserve at home (see keep_reserve).
    Unchanged during the land grab, so expansion stays fast."""
    if not any(action_mask[i] for i in _SENDS) or not land_grab_over(tick, land_tiles):
        return action_mask
    if reserve_amounts(me).any():
        return action_mask
    limited = action_mask.copy()
    limited[list(_SENDS)] = False
    return limited


def keep_reserve(amount_mask: np.ndarray, action: int, tick, me, land_tiles: int | None
                 ) -> np.ndarray:
    """``amount_mask`` for an attack or boat without the amounts that would
    take the army below the reserve, once the land grab is over. Measured
    with the reserve cost capped at -25 a game: the cap was hit in 3 games
    of 4, after which draining was free; peaks of 59-73% of the map with
    the army below the reserve 46-81% of the game, each one overrun by the
    nation. Unchanged for other actions and during the land grab."""
    if action not in _SENDS or not land_grab_over(tick, land_tiles):
        return amount_mask
    return amount_mask & reserve_amounts(me)


def land_tiles_of(header) -> int:
    """The map's land tiles (for the defense-post allowance)."""
    return int(((decode_terrain(header) >> _IS_LAND_BIT) & 1).sum())


class RLMaskedAgent(PolicyAgent):
    """``PolicyAgent`` with RL training's masks, for playing an RL
    checkpoint by the rules it trained under."""

    land_tiles: int | None = None

    def reset(self, header: Any) -> None:
        super().reset(header)
        self.land_tiles = land_tiles_of(header)

    def limit_action_types(self, mask: np.ndarray, tick: Any, me: Any) -> np.ndarray:
        mask = no_donations(no_boats_when_drained(mask, me))
        mask = keep_reserve_actions(mask, tick, me, self.land_tiles)
        return no_alliance_with_last_rival(mask, tick, me)

    def limit_amounts(self, mask: np.ndarray, action: int, tick: Any, me: Any) -> np.ndarray:
        return keep_reserve(mask, action, tick, me, self.land_tiles)

    def limit_units(self, mask: np.ndarray, tick: Any, me: Any) -> np.ndarray:
        return limit_defense_posts(mask, tick, me, self.land_tiles)

    def limit_tiles(self, mask: np.ndarray, inputs: Any, action: str, unit: str | None
                    ) -> np.ndarray:
        return no_friendly_fire(mask, inputs.spatial, unit) if action == "build_unit" else mask

    def limit_players(self, mask: np.ndarray, action: int, candidate_ids: Any, tick: Any
                      ) -> np.ndarray:
        return no_tribe_alliances(mask, action, candidate_ids, tick)
