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
) -> OpenFrontEnv:
    """An env with no engine behind it: _reward only needs prev, the phase,
    the idle streak, the reserve breach, this step's events, the step count,
    whether the agent is alive, the players' tiles (for the step cap) and
    _stats."""
    env = OpenFrontEnv.__new__(OpenFrontEnv)
    env.prev, env.phase, env.idle_streak = prev, 1, 0
    env.reserve_breach = reserve_breach
    env.events = {**env_module._no_events(), **(events or {})}
    env.cities_built = cities_built
    env.steps, env.max_steps, env.survival_paid = steps, max_steps, survival_paid
    env.viewer = 1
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


def test_first_income_from_zero_gold_is_not_a_spike() -> None:
    reward, terms = _env(_stats(gold=0.0), _stats(gold=1000.0))._reward(done=False, won=False)
    assert terms["gold_growth"] == 0.0
    assert abs(reward) < 1.0


def test_gold_growth_from_a_nonzero_base_is_still_relative() -> None:
    _, terms = _env(_stats(gold=1000.0), _stats(gold=2000.0))._reward(done=False, won=False)
    assert terms["gold_growth"] == pytest.approx(1.0)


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
    all-in attack is worth more than the reserve cost."""
    reward = _step(_env(_stats(tiles=100), _stats(tiles=200), reserve_breach=1.0))
    assert reward > 0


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


def test_step_cap_keeps_the_survival_bonus_only_as_the_largest() -> None:
    paid = 39.98
    largest = _env(_stats(tiles=5000), _stats(tiles=5000), others_tiles=4000, survival_paid=paid)
    smaller = _env(_stats(tiles=426), _stats(tiles=426), others_tiles=4000, survival_paid=paid)
    bonus = env_module.SURVIVAL_BONUS
    assert _step(largest, truncated=True) == pytest.approx(bonus)
    assert _step(smaller, truncated=True) == pytest.approx(bonus - (paid + bonus))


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
    cap_largest = full + _step(_env(same, same, others_tiles=0, survival_paid=full), truncated=True)
    cap_smaller = full + _step(
        _env(same, same, others_tiles=10_000, survival_paid=full), truncated=True
    )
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


def test_idle_defense_posts_cost() -> None:
    assert _reward_for(idle_defense_posts=1) == pytest.approx(-env_module.IDLE_DEFENSE_POST_COST)


def test_the_first_cheap_cities_pay_the_most() -> None:
    same = _stats()
    first = _env(same, same, events={"cities_built": 1})
    late = _env(same, same, events={"cities_built": 1}, cities_built=env_module.CHEAP_CITIES)
    base = _step(_env(same, same))
    assert _step(first) - base == pytest.approx(env_module.CITY_BONUS_FIRST)
    assert first.cities_built == 1
    assert _step(late) - base == pytest.approx(env_module.CITY_BONUS_LATER)


def test_two_cities_in_one_step_straddling_the_cheap_ones() -> None:
    same = _stats()
    env = _env(same, same, events={"cities_built": 2}, cities_built=env_module.CHEAP_CITIES - 1)
    gained = _step(env) - _step(_env(same, same))
    assert gained == pytest.approx(env_module.CITY_BONUS_FIRST + env_module.CITY_BONUS_LATER)


def _unit(uid: int, kind: str, owner: int = 1, building: bool = True) -> SimpleNamespace:
    return SimpleNamespace(id=uid, type=kind, ownerSmallID=owner, isUnderConstruction=building)


def _events_env(after_units, after_attacks=(), before_attacks=()):
    env = OpenFrontEnv.__new__(OpenFrontEnv)
    env.viewer = 1
    players = [
        SimpleNamespace(id="me", smallID=1, type="HUMAN"),
        SimpleNamespace(id="tribe", smallID=2, type="BOT"),
        SimpleNamespace(id="nation", smallID=3, type="NATION"),
    ]
    before = SimpleNamespace(
        players=players, units=[_unit(1, "City")], attacks=list(before_attacks)
    )
    after = SimpleNamespace(players=players, units=list(after_units), attacks=list(after_attacks))
    env.game = SimpleNamespace(tick=after)
    return env, before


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
        _unit(5, "Defense Post"),  # new, nobody attacking
    ]
    env, before = _events_env(units)
    events = env._events(None, before, env._own_unit_ids(before))
    assert events["cities_built"] == 1
    assert events["idle_defense_posts"] == 1


def test_a_defense_post_under_attack_is_free() -> None:
    incoming = [SimpleNamespace(attackerSmallID=3, targetSmallID=1, retreating=False)]
    env, before = _events_env([_unit(5, "Defense Post")], before_attacks=incoming)
    assert env._events(None, before, env._own_unit_ids(before))["idle_defense_posts"] == 0
