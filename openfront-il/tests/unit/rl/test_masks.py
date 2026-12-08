"""RL training's action masks (openfront_rl/masks.py), shared by
RL_train.py's rollouts and scripts/06_play_live.py --rl-masks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from openfront_il.agent.play import PolicyAgent  # noqa: E402
from openfront_il.features.action_encoder import (  # noqa: E402
    ACTION_TYPES,
    AMOUNT_BUCKET_VALUES,
    UNIT_TYPES,
)
from openfront_il.features.observation_encoder import SPATIAL_CHANNELS  # noqa: E402
from openfront_rl import masks  # noqa: E402


def test_defense_posts_are_masked_once_it_has_its_allowance() -> None:
    post = masks.DEFENSE_POST
    mask = np.ones(len(UNIT_TYPES), dtype=bool)
    me = SimpleNamespace(smallID=1, numTilesOwned=200)  # 20% of 1000: 4 allowed

    def limited(posts: int, owner: int = 1, land: int | None = 1000) -> np.ndarray:
        units = [SimpleNamespace(ownerSmallID=owner, type="Defense Post") for _ in range(posts)]
        units.append(SimpleNamespace(ownerSmallID=1, type="City"))
        return masks.limit_defense_posts(mask, SimpleNamespace(units=units), me, land)

    assert limited(3)[post]
    assert not limited(4)[post]
    assert limited(4).sum() == mask.sum() - 1  # nothing else taken out
    assert limited(10, owner=2)[post]  # someone else's posts don't count
    assert limited(10, land=None)[post]  # no land count: no limit
    assert mask[post]  # the caller's mask isn't changed


def test_tribes_cant_be_asked_for_an_alliance() -> None:
    tick = SimpleNamespace(
        players=[
            SimpleNamespace(smallID=2, type="BOT"),
            SimpleNamespace(smallID=3, type="NATION"),
        ]
    )
    ids = np.array([2, 3, 0])  # 0: padding
    mask = np.array([True, True, False])
    for name in ("allianceRequest", "allianceExtension"):
        action = ACTION_TYPES.index(name)
        assert masks.no_tribe_alliances(mask, action, ids, tick).tolist() == [False, True, False]
    attack = ACTION_TYPES.index("attack")
    assert masks.no_tribe_alliances(mask, attack, ids, tick).tolist() == [True, True, False]


def _spatial(mine: np.ndarray, ally: np.ndarray | None = None) -> np.ndarray:
    spatial = np.zeros((len(SPATIAL_CHANNELS), *mine.shape), dtype=np.uint8)
    spatial[SPATIAL_CHANNELS.index("owned_by_viewer")] = mine
    if ally is not None:
        spatial[SPATIAL_CHANNELS.index("owned_by_ally")] = ally
    return spatial


def test_near_friendly_land_is_a_square_around_own_and_ally_land() -> None:
    mine = np.zeros((10, 10), dtype=bool)
    mine[0, 0] = True
    ally = np.zeros((10, 10), dtype=bool)
    ally[9, 9] = True
    near = masks.near_friendly_land(_spatial(mine, ally), radius=2)
    assert near[:3, :3].all() and near[7:, 7:].all()
    assert near.sum() == 18  # two 3x3 corners of a 5x5 square
    assert not near[5, 5]


def test_nukes_cant_be_aimed_where_the_blast_reaches_its_own_land() -> None:
    """Measured: its nukes were landing on its own territory."""
    mine = np.zeros((100, 100), dtype=bool)
    mine[:, :20] = True  # its land: the first 20 columns
    spatial = _spatial(mine)
    targets = ~mine  # anywhere not its own, as encode_tile_target_mask allows
    atom = masks.no_friendly_fire(targets, spatial, "Atom Bomb")
    assert not atom[:, :50].any()  # within 30 of column 19
    assert atom[:, 50:].all()
    assert not masks.no_friendly_fire(targets, spatial, "Hydrogen Bomb").any()  # 100 tiles
    assert (masks.no_friendly_fire(targets, spatial, "City") == targets).all()
    assert (masks.no_friendly_fire(targets, spatial, None) == targets).all()


def test_no_boats_while_the_army_is_below_the_reserve() -> None:
    mask = np.ones(len(ACTION_TYPES), dtype=bool)
    boat = masks.BOAT

    def limited(troops: float, max_troops: float | None = 100_000.0) -> np.ndarray:
        me = SimpleNamespace(troops=troops, maxTroops=max_troops)
        return masks.no_boats_when_drained(mask, me)

    assert not limited(29_000.0)[boat]  # below the 30% line
    assert limited(29_000.0).sum() == mask.sum() - 1  # nothing else taken out
    assert limited(30_000.0)[boat]
    assert limited(5_000.0, max_troops=None)[boat]  # no engine max: no limit
    assert mask[boat]  # the caller's mask isn't changed


def test_troop_and_gold_donations_are_masked() -> None:
    mask = np.ones(len(ACTION_TYPES), dtype=bool)
    limited = masks.no_donations(mask)
    assert not limited[masks.DONATE_TROOPS] and not limited[masks.DONATE_GOLD]
    assert limited.sum() == mask.sum() - 2  # nothing else taken out
    assert mask[masks.DONATE_TROOPS] and mask[masks.DONATE_GOLD]  # caller's mask unchanged


def test_no_alliances_once_only_one_rival_is_left() -> None:
    mask = np.ones(len(ACTION_TYPES), dtype=bool)
    asks = [ACTION_TYPES.index("allianceRequest"), ACTION_TYPES.index("allianceExtension")]
    me = SimpleNamespace(smallID=1)

    def limited(*others: bool) -> np.ndarray:  # alive flags of the other players
        players = [SimpleNamespace(smallID=1, isAlive=True)]
        players += [SimpleNamespace(smallID=i + 2, isAlive=a) for i, a in enumerate(others)]
        return masks.no_alliance_with_last_rival(mask, SimpleNamespace(players=players), me)

    assert limited(True, True)[asks].all()  # someone else to team up against
    assert limited(True, True, False)[asks].all()
    one_left = limited(True, False, False)
    assert not one_left[asks].any()
    assert one_left.sum() == mask.sum() - 2  # nothing else taken out
    assert one_left[ACTION_TYPES.index("breakAlliance")]
    assert mask[asks].all()  # the caller's mask isn't changed


def _board(unowned: int, land: int = 1000) -> SimpleNamespace:
    """A tick whose players own all but ``unowned`` of ``land`` tiles."""
    return SimpleNamespace(players=[SimpleNamespace(numTilesOwned=land - unowned)])


def test_the_land_grab_is_over_at_2_percent_unowned() -> None:
    assert not masks.land_grab_over(_board(unowned=21), 1000)
    assert masks.land_grab_over(_board(unowned=20), 1000)
    assert not masks.land_grab_over(_board(unowned=0), None)  # no land count


def test_after_the_land_grab_attacks_keep_the_reserve_at_home() -> None:
    ones = np.ones(len(AMOUNT_BUCKET_VALUES), dtype=bool)
    attack, boat = masks.ATTACK, masks.BOAT
    half = SimpleNamespace(troops=50_000.0, maxTroops=100_000.0)  # 50% of max
    after = _board(unowned=0)

    allowed = masks.keep_reserve(ones, attack, after, half, 1000)
    shares = np.asarray(AMOUNT_BUCKET_VALUES)
    # 50k * (1 - share) >= 30k  <=>  share <= 0.4
    assert (allowed == (shares <= 0.4)).all()
    assert (masks.keep_reserve(ones, boat, after, half, 1000) == allowed).all()

    during = _board(unowned=500)
    assert masks.keep_reserve(ones, attack, during, half, 1000).all()  # land grab: free
    build = ACTION_TYPES.index("build_unit")
    assert masks.keep_reserve(ones, build, after, half, 1000).all()
    unknown = SimpleNamespace(troops=50_000.0, maxTroops=None)
    assert masks.keep_reserve(ones, attack, after, unknown, 1000).all()


def test_after_the_land_grab_no_attacks_from_below_the_reserve() -> None:
    mask = np.ones(len(ACTION_TYPES), dtype=bool)
    after, during = _board(unowned=0), _board(unowned=500)
    low = SimpleNamespace(troops=30_500.0, maxTroops=100_000.0)  # even 2.5% breaks it
    ok = SimpleNamespace(troops=60_000.0, maxTroops=100_000.0)

    limited = masks.keep_reserve_actions(mask, after, low, 1000)
    assert not limited[masks.ATTACK] and not limited[masks.BOAT]
    assert limited.sum() == mask.sum() - 2  # nothing else taken out
    assert masks.keep_reserve_actions(mask, after, ok, 1000)[masks.ATTACK]
    assert masks.keep_reserve_actions(mask, during, low, 1000)[masks.ATTACK]
    assert mask[masks.ATTACK]  # the caller's mask isn't changed


# ------------------------------------------------- the agent used for local play


def _agent(cls: type[PolicyAgent]) -> PolicyAgent:
    agent = cls.__new__(cls)  # the hooks don't touch the policy
    agent.land_tiles = 1000
    return agent


def test_the_plain_agent_adds_no_masks() -> None:
    """06_play_live.py without --rl-masks plays as before."""
    agent = _agent(PolicyAgent)
    mask = np.ones(len(ACTION_TYPES), dtype=bool)
    me = SimpleNamespace(troops=1.0, maxTroops=100_000.0)
    assert agent.limit_action_types(mask, None, me) is mask
    assert agent.limit_units(mask, None, me) is mask
    assert agent.limit_tiles(mask, None, "build_unit", "Atom Bomb") is mask
    assert agent.limit_players(mask, 0, np.array([]), None) is mask
    assert agent.limit_amounts(mask, masks.ATTACK, None, me) is mask


def test_the_rl_agent_applies_the_training_masks() -> None:
    agent = _agent(masks.RLMaskedAgent)
    drained = SimpleNamespace(smallID=1, troops=1.0, maxTroops=100_000.0, numTilesOwned=10)
    one_rival = SimpleNamespace(players=[
        SimpleNamespace(smallID=1, isAlive=True, numTilesOwned=10),
        SimpleNamespace(smallID=2, isAlive=True, numTilesOwned=990),  # land grab over
    ])
    actions = agent.limit_action_types(np.ones(len(ACTION_TYPES), dtype=bool), one_rival, drained)
    assert not actions[masks.BOAT] and not actions[masks.DONATE_TROOPS]
    assert not actions[masks.DONATE_GOLD]
    assert not actions[ACTION_TYPES.index("allianceExtension")]
    assert not actions[masks.ATTACK]  # drained after the land grab
    amounts = agent.limit_amounts(np.ones(len(AMOUNT_BUCKET_VALUES), dtype=bool),
                                  masks.ATTACK, one_rival, drained)
    assert not amounts.any()

    posts = SimpleNamespace(units=[SimpleNamespace(ownerSmallID=1, type="Defense Post")])
    units = agent.limit_units(np.ones(len(UNIT_TYPES), dtype=bool), posts, drained)
    assert not units[masks.DEFENSE_POST]  # 1% of the map: 1 allowed, 1 owned

    mine = np.zeros((100, 100), dtype=bool)
    mine[:, :20] = True
    inputs = SimpleNamespace(spatial=_spatial(mine))
    tiles = agent.limit_tiles(~mine, inputs, "build_unit", "Atom Bomb")
    assert not tiles[:, :50].any()
    assert (agent.limit_tiles(~mine, inputs, "attack", None) == ~mine).all()
