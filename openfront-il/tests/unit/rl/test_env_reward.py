"""``OpenFrontEnv._reward``: the per-step terms (growth from nothing scores 0
instead of a spike, since gold starts every game at 0; tiles and troops as
log changes, so a drop and the regrowth back cancel out), the troop-reserve
cost, the survival bonus and the terminal rewards."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("gymnasium")

from openfront_rl import env as env_module  # noqa: E402
from openfront_rl.env import OpenFrontEnv  # noqa: E402

MAX_TROOPS = 100_000.0
LINE = env_module.RESERVE * MAX_TROOPS  # the reserve line: 30k troops


def _stats(**overrides: float) -> dict[str, float]:
    stats = {
        "tiles": 50,
        "gold": 0.0,
        "troops": 1000.0,
        "allies": 0,
        "enemy_tiles": 500,
        "enemies_alive": 4,
    }
    stats.update(overrides)
    return stats


def _player(small_id: int, tiles: int) -> SimpleNamespace:
    return SimpleNamespace(smallID=small_id, numTilesOwned=tiles)


def _env(
    prev: dict[str, float],
    now: dict[str, float],
    *,
    alive: bool = True,
    troops: float = 1000.0,
    max_troops: float | None = MAX_TROOPS,
    reserve_breach: float = 0.0,
    steps: int = 1,
    max_steps: int | None = 2000,
    survival_paid: float = 0.0,
    others_tiles: int = 10,
    events: dict[str, int] | None = None,
    cities_built: int = 0,
    land_tiles: int = 10_000,
) -> OpenFrontEnv:
    """An env with no engine behind it: _reward only needs prev, the phase,
    the idle streak, the reserve breach, this step's events, the step count,
    whether the agent is alive, the players' tiles (for the step cap) and
    _stats."""
    env = OpenFrontEnv.__new__(OpenFrontEnv)
    env.prev, env.phase, env.idle_streak = prev, 1, 0
    env.reserve_breach, env.reserve_charged = reserve_breach, 0.0
    env.events = {**env_module._no_events(), **(events or {})}
    env.cities_built = cities_built
    env.costs_paid = {}
    env.steps, env.max_steps, env.survival_paid = steps, max_steps, survival_paid
    env.viewer = 1
    env.land_tiles = land_tiles
    agent = SimpleNamespace(troops=troops, maxTroops=max_troops, numTilesOwned=int(now["tiles"]))
    players = [_player(1, int(now["tiles"])), _player(2, others_tiles)]
    env.game = SimpleNamespace(
        agent=agent if alive else None, tick=SimpleNamespace(players=players)
    )
    env._stats = lambda: now  # type: ignore[method-assign]
    env._update_phase = lambda: None  # type: ignore[method-assign]
    return env


def _step(
    env: OpenFrontEnv, *, done: bool = False, won: bool = False, truncated: bool = False
) -> float:
    reward, _ = env._reward(done=done, won=won, truncated=truncated)
    return reward


# ------------------------------------------------------------------ growth terms


def _gold_term(before: float, after: float) -> float:
    _, terms = _env(_stats(gold=before), _stats(gold=after))._reward(done=False, won=False)
    return terms["gold"]


def test_first_income_from_zero_gold_is_not_a_spike() -> None:
    assert 0.0 < _gold_term(0.0, 1000.0) < 0.1


def test_spending_and_regrowing_gold_nets_zero() -> None:
    """gold_spent paid for the spend and gold_growth for the regrowth, so
    build -> regrow -> build paid every cycle: a loss scored +8."""
    spend = _gold_term(1_000_000.0, 0.0)
    regrow = [_gold_term(g, g + 100_000.0) for g in range(0, 1_000_000, 100_000)]
    assert spend < 0
    assert spend + sum(regrow) == pytest.approx(0.0)


def test_real_gold_growth_still_pays() -> None:
    assert _gold_term(0.0, 200_000.0) == pytest.approx(math.log(21))


def test_army_growth_from_a_tiny_base_is_capped() -> None:
    """A kill at 158 troops once took the army to ~1.25M in one step."""
    _, terms = _env(_stats(troops=158.0), _stats(troops=1_250_000.0))._reward(done=False, won=False)
    assert terms["army"] == pytest.approx(env_module.LOG_CAP)


def test_tiles_from_zero_are_not_a_spike_either() -> None:
    _, terms = _env(_stats(tiles=0), _stats(tiles=52))._reward(done=False, won=False)
    assert terms["tiles"] == 0.0


@pytest.mark.parametrize("key", ["troops", "tiles"])
def test_a_drop_and_the_regrowth_back_cancel_out(key: str) -> None:
    """Draining the army by attacking and letting it regrow used to pay every
    time (army counted only growth): a game that clung on at 426 tiles
    scored more than any win."""
    term = "army" if key == "troops" else "tiles"
    _, down = _env(_stats(**{key: 1000.0}), _stats(**{key: 500.0}))._reward(done=False, won=False)
    _, up = _env(_stats(**{key: 500.0}), _stats(**{key: 1000.0}))._reward(done=False, won=False)
    assert down[term] == pytest.approx(-math.log(2))
    assert down[term] + up[term] == pytest.approx(0.0)


def test_losing_everything_is_capped() -> None:
    _, terms = _env(_stats(tiles=40_000), _stats(tiles=0))._reward(done=False, won=False)
    assert terms["tiles"] == pytest.approx(-env_module.LOG_CAP)


# ----------------------------------------------------------------- troop reserve


def _breach(
    troops: float,
    sent: float | None,
    *,
    kind: str = "attack",
    max_troops: float | None = MAX_TROOPS,
) -> float:
    env = _env(_stats(), _stats(), troops=troops, max_troops=max_troops)
    return env._reserve_breach({"type": kind, "troops": sent})


def test_attacking_from_above_the_reserve_is_free() -> None:
    assert _breach(60_000.0, 30_000.0) == 0.0  # lands exactly on the line


def test_only_what_the_attack_takes_below_the_line_counts() -> None:
    assert _breach(60_000.0, 45_000.0) == pytest.approx(15_000.0 / LINE)  # 15k below
    # Already under the line: a small army isn't punished for being small,
    # only for what each attack takes out of it.
    assert _breach(10_000.0, 5_000.0) == pytest.approx(5_000.0 / LINE)
    assert _breach(10_000.0, 0.0) == 0.0


def test_a_string_of_small_attacks_pays_for_each_one() -> None:
    """Five attacks of 30% each leave 17% of the army: each pays for the
    part below the line, adding up to the whole drop below it."""
    troops, total = 40_000.0, 0.0
    for _ in range(5):
        sent = 0.3 * troops
        total += _breach(troops, sent)
        troops -= sent
    assert total == pytest.approx((LINE - troops) / LINE)
    assert total > 0.5


def test_sending_everything_from_the_line_is_the_most_it_costs() -> None:
    assert _breach(LINE, LINE) == pytest.approx(1.0)
    assert _breach(LINE, 10 * LINE) == pytest.approx(1.0)  # can't send more than it has


@pytest.mark.parametrize(
    ("kind", "sent", "max_troops"),
    [
        ("attack", None, MAX_TROOPS),  # the engine's default amount
        ("donate_troops", 9_000.0, MAX_TROOPS),  # not an attack
        ("attack", 9_000.0, None),  # snapshot without the engine's cap
        ("attack", 9_000.0, 0.0),
    ],
)
def test_no_breach_when_there_is_nothing_to_judge(
    kind: str, sent: float | None, max_troops: float | None
) -> None:
    assert _breach(10_000.0, sent, kind=kind, max_troops=max_troops) == 0.0


def test_no_intent_is_no_breach() -> None:
    assert _env(_stats(), _stats())._reserve_breach(None) == 0.0


def test_the_breach_costs_reserve_cost() -> None:
    same = _stats()
    clean = _step(_env(same, same))
    breached, terms = _env(same, same, reserve_breach=0.4)._reward(done=False, won=False)
    assert terms["reserve_breach"] == pytest.approx(0.4)
    assert breached == pytest.approx(clean - 0.4 * env_module.RESERVE_COST)


def test_a_big_attack_that_takes_enough_land_still_pays() -> None:
    """The cost is a trade-off, not a ban: doubling territory with an
    attack that dips a third of the way below the line still pays. Sending
    the whole reserve (army to 0) doesn't, since RESERVE_COST 1.5: an empty
    army barely regrows and invites the counterattack that loses it all."""
    def doubling(breach: float) -> float:
        return _step(_env(_stats(tiles=100), _stats(tiles=200), reserve_breach=breach))

    assert doubling(1 / 3) > 0
    assert doubling(1.0) < 0


# ------------------------------------------------------------ survival and ends


def test_survival_bonus_only_while_alive_and_playing() -> None:
    same = _stats()
    alive_env = _env(same, same)
    alive = _step(alive_env)
    dead = _step(_env(same, same, alive=False))
    assert alive == pytest.approx(env_module.SURVIVAL_BONUS)
    assert alive_env.survival_paid == pytest.approx(env_module.SURVIVAL_BONUS)
    assert dead == pytest.approx(0.0)


def test_a_win_also_pays_the_survival_bonus_for_the_steps_left() -> None:
    same = _stats()
    won = _step(_env(same, same, steps=500, max_steps=2000), done=True, won=True)
    assert won == pytest.approx(env_module.WIN_BONUS + env_module.SURVIVAL_BONUS * 1500)


def test_a_loss_takes_back_the_survival_bonus() -> None:
    same = _stats()
    lost = _step(_env(same, same, alive=False, survival_paid=17.0), done=True, won=False)
    assert lost == pytest.approx(-env_module.LOSS_PENALTY - 17.0)


def test_step_cap_keeps_the_survival_bonus_by_progress_to_the_win() -> None:
    """Measured against the leader's land, a 31% vs 40% stalemate kept 78%
    (+40.6, almost half a win). Now: share of the map / 80%."""
    paid = 39.98
    bonus = env_module.SURVIVAL_BONUS
    total = paid + bonus  # what it has collected after this step

    def at_cap(mine: int, leader: int) -> float:  # tiles of a 1000-tile map
        env = _env(_stats(tiles=mine), _stats(tiles=mine), others_tiles=leader,
                   survival_paid=paid, land_tiles=1000)
        return _step(env, truncated=True)

    # The largest keeps only its share too: allied and leading at the cap
    # isn't a win.
    assert at_cap(460, 370) == pytest.approx(bonus - total * (1 - 0.46 / 0.8))
    assert at_cap(800, 100) == pytest.approx(bonus)  # 80% of the map: keeps it all
    assert at_cap(310, 400) == pytest.approx(bonus - total * (1 - 0.31 / 0.8))  # keeps 39%
    assert at_cap(480, 520) == pytest.approx(bonus - total * (1 - 0.48 / 0.8))  # keeps 60%
    assert at_cap(480, 520) > at_cap(310, 400) > at_cap(50, 800)


def test_progress_to_win() -> None:
    def progress(mine: int, other: int) -> float:
        return _env(_stats(), _stats(tiles=mine), others_tiles=other,
                    land_tiles=1000).progress_to_win()

    assert progress(400, 500) == pytest.approx(0.5)
    assert progress(310, 400) == pytest.approx(0.3875)
    assert progress(300, 200) == pytest.approx(0.375)  # the largest: still its share
    assert progress(900, 50) == 1.0  # capped at 1
    assert progress(0, 500) == 0.0


def test_outcomes_are_ordered_win_cap_largest_cap_smaller_loss() -> None:
    """Whole-game survival only (no growth): a full 2000-step game collects
    40 in survival bonus. An early win must beat every other way to end."""
    full = env_module.SURVIVAL_BONUS * 1999
    same = _stats()
    early_win = _step(
        _env(same, same, steps=300, survival_paid=env_module.SURVIVAL_BONUS * 299),
        done=True,
        won=True,
    )
    early_win += env_module.SURVIVAL_BONUS * 299
    def at_cap(tiles: int, others: int) -> float:
        held = _stats(tiles=tiles)
        env = _env(held, held, others_tiles=others, survival_paid=full, land_tiles=1000)
        return full + _step(env, truncated=True)

    cap_largest = at_cap(600, 300)
    cap_smaller = at_cap(200, 700)
    late_loss = full + _step(
        _env(same, same, alive=False, survival_paid=full), done=True, won=False
    )
    assert early_win > cap_largest > cap_smaller > late_loss
    assert late_loss < 0


# -------------------------------------------------------- diplomacy and buildings


def _reward_for(**events: int) -> float:
    same = _stats()
    return _step(_env(same, same, events=events)) - _step(_env(same, same))


def test_breaking_an_alliance_is_heavily_charged() -> None:
    assert _reward_for(alliances_broken=1) == pytest.approx(-env_module.BREAK_ALLIANCE_COST)


def test_asking_a_tribe_for_an_alliance_costs() -> None:
    assert _reward_for(tribe_alliance_asks=1) == pytest.approx(-env_module.TRIBE_ALLIANCE_COST)


def test_defense_posts_allowed_grow_with_land() -> None:
    allowed = env_module.defense_posts_allowed
    assert allowed(200, 1000) == 4  # 20% of the map
    assert allowed(10, 1000) == 1  # a small empire still gets one
    assert allowed(0, 1000) == 1
    assert allowed(800, 1000) == 16


def test_attack_terms() -> None:
    assert _reward_for(attacks_sent=1) == pytest.approx(-env_module.ATTACK_COST)
    assert _reward_for(provocation=0.5) == pytest.approx(-0.5 * env_module.PROVOKE_COST)
    assert _reward_for(nations_killed=1) == pytest.approx(env_module.NATION_KILL_BONUS)


def test_the_first_cheap_cities_pay_the_most() -> None:
    same = _stats()
    first = _env(same, same, events={"cities_built": 1})
    late = _env(same, same, events={"cities_built": 1}, cities_built=env_module.CHEAP_CITIES)
    base = _step(_env(same, same))
    assert _step(first) - base == pytest.approx(env_module.CITY_BONUS_FIRST)
    assert first.cities_built == 1
    assert _step(late) - base == pytest.approx(env_module.CITY_BONUS_LATER)


def test_cities_past_the_bonus_count_pay_nothing() -> None:
    """Uncapped, a loss with 33 cities scored +26.8."""
    same = _stats()
    env = _env(same, same, events={"cities_built": 1}, cities_built=env_module.BONUS_CITIES)
    assert _step(env) == pytest.approx(_step(_env(same, same)))
    assert env.cities_built == env_module.BONUS_CITIES + 1


def test_two_cities_in_one_step_straddling_the_cheap_ones() -> None:
    same = _stats()
    env = _env(same, same, events={"cities_built": 2}, cities_built=env_module.CHEAP_CITIES - 1)
    gained = _step(env) - _step(_env(same, same))
    assert gained == pytest.approx(env_module.CITY_BONUS_FIRST + env_module.CITY_BONUS_LATER)


def _unit(uid: int, kind: str, owner: int = 1, building: bool = True) -> SimpleNamespace:
    return SimpleNamespace(id=uid, type=kind, ownerSmallID=owner, isUnderConstruction=building)


def _p(pid: str, small_id: int, kind: str, *, tiles: int = 100, troops: float = 10_000.0,
       alive: bool = True) -> SimpleNamespace:
    return SimpleNamespace(id=pid, smallID=small_id, type=kind, numTilesOwned=tiles,
                           troops=troops, isAlive=alive)


def _players(**overrides: SimpleNamespace) -> list[SimpleNamespace]:
    players = {
        "me": _p("me", 1, "HUMAN"),
        "tribe": _p("tribe", 2, "BOT"),
        "nation": _p("nation", 3, "NATION"),
    }
    players.update(overrides)
    return list(players.values())


def _attack(target: int, attacker: int = 1) -> SimpleNamespace:
    return SimpleNamespace(attackerSmallID=attacker, targetSmallID=target, retreating=False)


def _events_env(after_units, after_attacks=(), before_attacks=(), *, before_players=None,
                after_players=None, land_tiles=1000, before_units=None):
    env = OpenFrontEnv.__new__(OpenFrontEnv)
    env.viewer = 1
    env.land_tiles = land_tiles
    before = SimpleNamespace(
        players=before_players or _players(),
        units=[_unit(1, "City")] if before_units is None else list(before_units),
        attacks=list(before_attacks),
    )
    after = SimpleNamespace(players=after_players or _players(), units=list(after_units),
                            attacks=list(after_attacks))
    env.game = SimpleNamespace(tick=after)
    return env, before


def _events_for(intent, **kwargs):
    env, before = _events_env([], **kwargs)
    return env._events(intent, before, env._own_unit_ids(before))


def test_events_from_intents() -> None:
    env, before = _events_env([])
    own = env._own_unit_ids(before)
    assert (
        env._events({"type": "breakAlliance", "recipient": "nation"}, before, own)[
            "alliances_broken"
        ]
        == 1
    )
    assert (
        env._events({"type": "allianceRequest", "recipient": "tribe"}, before, own)[
            "tribe_alliance_asks"
        ]
        == 1
    )
    assert (
        env._events({"type": "allianceExtension", "recipient": "tribe"}, before, own)[
            "tribe_alliance_asks"
        ]
        == 1
    )
    assert (
        env._events({"type": "allianceRequest", "recipient": "nation"}, before, own)[
            "tribe_alliance_asks"
        ]
        == 0
    )
    assert env._events(None, before, own) == env_module._no_events()


def test_events_count_only_new_buildings_it_started() -> None:
    units = [
        _unit(1, "City"),  # already had it
        _unit(2, "City"),  # new, under construction: built
        _unit(3, "City", building=False),  # new but finished: captured
        _unit(4, "City", owner=3),  # someone else's
    ]
    env, before = _events_env(units)
    events = env._events(None, before, env._own_unit_ids(before))
    assert events["cities_built"] == 1


def test_attacks_on_nations_and_boats_are_counted_tribes_are_free() -> None:
    def sent(intent: dict) -> int:
        return _events_for(intent)["attacks_sent"]

    assert sent({"type": "attack", "targetID": "nation", "troops": 1.0}) == 1
    assert sent({"type": "boat", "troops": 1.0}) == 1
    assert sent({"type": "attack", "targetID": "tribe", "troops": 1.0}) == 0
    assert sent({"type": "attack", "targetID": None, "troops": 1.0}) == 0  # unclaimed land
    assert sent({"type": "donate_troops", "troops": 1.0}) == 0


def test_a_token_attack_on_a_nation_is_a_provocation() -> None:
    # The nation has 10k troops: 5k (PROVOKE_RATIO) or more is free.
    def provocation(target: str, troops: float | None) -> float:
        intent = {"type": "attack", "targetID": target, "troops": troops}
        return _events_for(intent)["provocation"]

    assert provocation("nation", 5_000.0) == 0.0
    assert provocation("nation", 9_000.0) == 0.0
    assert provocation("nation", 1_000.0) == pytest.approx(0.8)
    assert provocation("nation", 0.0) == pytest.approx(1.0)
    assert provocation("tribe", 100.0) == 0.0  # tribes don't count
    assert provocation(None, 100.0) == 0.0  # terra nullius
    assert provocation("nation", None) == 0.0  # the engine's default amount


def test_attacking_a_nation_already_at_war_is_not_a_provocation() -> None:
    """Charged on every small attack on a nation, a game at the step cap as
    the largest (75% of the map) scored -526."""
    intent = {"type": "attack", "targetID": "nation", "troops": 100.0}
    assert _events_for(intent, before_attacks=[_attack(3)])["provocation"] == 0.0  # ours
    assert _events_for(intent, before_attacks=[_attack(1, attacker=3)])["provocation"] == 0.0
    # Someone else fighting the nation doesn't make it our war.
    assert _events_for(intent, before_attacks=[_attack(3, attacker=2)])["provocation"] > 0.9


def test_attack_and_provocation_costs_stop_at_a_per_game_cap() -> None:
    same = _stats()
    env = _env(same, same, events={"attacks_sent": 1, "provocation": 1.0})
    base = _step(_env(same, same))
    total = 0.0
    for _ in range(2000):
        env.prev = same
        total += base - _step(env)
    assert total == pytest.approx(env_module.ATTACK_COST_CAP + env_module.PROVOKE_COST_CAP)
    assert total < env_module.LOSS_PENALTY


def test_a_provocation_counts_only_the_troops_it_has() -> None:
    poor = _players(me=_p("me", 1, "HUMAN", troops=1_000.0))
    intent = {"type": "attack", "targetID": "nation", "troops": 50_000.0}
    assert _events_for(intent, before_players=poor)["provocation"] == pytest.approx(0.8)


def test_killing_a_nation_needs_an_attack_on_it() -> None:
    dead = _players(nation=_p("nation", 3, "NATION", tiles=0, alive=False),
                    tribe=_p("tribe", 2, "BOT", tiles=0, alive=False))
    attacking = [_attack(3), _attack(2)]
    assert _events_for(None, before_attacks=attacking, after_players=dead)["nations_killed"] == 1
    assert _events_for(None, after_attacks=attacking, after_players=dead)["nations_killed"] == 1
    assert _events_for(None, after_players=dead)["nations_killed"] == 0  # someone else did it
    assert _events_for(None, before_attacks=attacking)["nations_killed"] == 0  # still alive


# ------------------------------------------------------------------- idle cost


def _idle_env(troops: float, max_troops: float | None, streak: int,
              phase: int = 3) -> OpenFrontEnv:
    env = _env(_stats(), _stats(), troops=troops, max_troops=max_troops)
    env.idle_streak, env.phase = streak, phase
    return env


def test_waiting_to_build_up_is_not_idling() -> None:
    line = env_module.BUILDUP_LEVEL * MAX_TROOPS
    assert _idle_env(line - 1, MAX_TROOPS, 0)._building_up()
    assert not _idle_env(line, MAX_TROOPS, 0)._building_up()
    assert not _idle_env(1.0, None, 0)._building_up()  # no engine cap: treat as idle


@pytest.mark.parametrize("phase", [1, 2])
def test_waiting_is_idling_during_the_land_grab(phase: int) -> None:
    """Free waiting with a small army made noops free all through the land
    grab, and Medium nations won it."""
    env = _idle_env(0.2 * MAX_TROOPS, MAX_TROOPS, 0, phase=phase)
    assert not env._building_up()
    assert env._is_idle(None)


def test_the_reserve_cost_stops_at_a_per_game_cap() -> None:
    """A Medium game paid -84 of it (-128 in all)."""
    same = _stats()
    env = _env(same, same, reserve_breach=1.0)
    base = _step(_env(same, same))
    total = 0.0
    for _ in range(200):
        env.prev = same
        total += base - _step(env)
    assert total == pytest.approx(env_module.RESERVE_COST_CAP)
    assert env.reserve_charged == 0.0  # nothing left to charge


def test_step_resets_the_idle_streak_while_building_up() -> None:
    def streak_after(troops: float) -> int:
        env = _idle_env(troops, MAX_TROOPS, 20)
        env.game.step = lambda *_: None
        env.ticks_per_step = 10
        env.encode_observations = False
        env._reward = lambda *_: (0.0, {})  # type: ignore[method-assign]
        env._events = lambda *_: env_module._no_events()  # type: ignore[method-assign]
        env.game.tick.units = []
        env.game.is_done, env.game.agent_won, env.game.agent_alive = False, None, True
        env.board = SimpleNamespace(observe=lambda *_: None)
        env.step(None)
        return env.idle_streak

    assert streak_after(0.2 * MAX_TROOPS) == 0
    assert streak_after(0.9 * MAX_TROOPS) == 21


@pytest.mark.parametrize(
    ("level", "intent", "idle"),
    [
        (0.95, None, True),
        (0.95, {"type": "build_unit"}, True),  # building doesn't excuse a full army
        (0.95, {"type": "allianceRequest"}, True),
        # A full army: only a real attack (25%+ of its troops) counts.
        (0.95, {"type": "attack", "troops": 0.30 * 0.95 * MAX_TROOPS}, False),
        (0.95, {"type": "boat", "troops": 0.25 * 0.95 * MAX_TROOPS}, False),
        (0.95, {"type": "attack", "troops": 0.10 * 0.95 * MAX_TROOPS}, True),  # a poke
        (0.95, {"type": "attack", "troops": None}, True),  # engine default
        (0.75, None, True),  # between the lines: noops count, as before
        (0.75, {"type": "build_unit"}, False),
        (0.75, {"type": "attack", "troops": 0.05 * 0.75 * MAX_TROOPS}, False),
        (0.3, None, False),  # building up
        (0.3, {"type": "build_unit"}, False),
    ],
)
def test_what_counts_as_idle(level: float, intent: dict | None, idle: bool) -> None:
    assert _idle_env(level * MAX_TROOPS, MAX_TROOPS, 0)._is_idle(intent) is idle


def test_the_idle_cost_stops_at_a_per_game_cap() -> None:
    same = _stats()
    env = _env(same, same)
    base = _step(_env(same, same))
    total = 0.0
    for streak in range(1, 1500):
        env.prev, env.idle_streak = same, streak
        total += base - _step(env)
    assert total == pytest.approx(env_module.IDLE_COST_GAME_CAP)
