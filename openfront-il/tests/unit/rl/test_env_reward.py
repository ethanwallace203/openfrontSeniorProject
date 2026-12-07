"""``OpenFrontEnv._reward``: relative terms (growth from nothing scores 0
instead of a spike, since gold starts every game at 0), the oversized-attack
cost, the survival bonus and the terminal rewards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("gymnasium")

from openfront_rl import env as env_module  # noqa: E402
from openfront_rl.env import OpenFrontEnv  # noqa: E402


def _stats(**overrides: float) -> dict[str, float]:
    stats = {"tiles": 50, "gold": 0.0, "troops": 1000.0, "allies": 0, "enemy_tiles": 500, "enemies_alive": 4}
    stats.update(overrides)
    return stats


def _env(
    prev: dict[str, float], now: dict[str, float], *, send_fraction: float = 0.0, alive: bool = True
) -> OpenFrontEnv:
    """An env with no engine behind it: _reward only needs prev, the phase,
    the idle streak, the send fraction, whether the agent is alive and _stats."""
    env = OpenFrontEnv.__new__(OpenFrontEnv)
    env.prev, env.phase, env.idle_streak = prev, 1, 0
    env.send_fraction = send_fraction
    env.game = SimpleNamespace(agent=SimpleNamespace(troops=1000.0) if alive else None)
    env._stats = lambda: now  # type: ignore[method-assign]
    env._update_phase = lambda: None  # type: ignore[method-assign]
    return env


def test_first_income_from_zero_gold_is_not_a_spike() -> None:
    reward, terms = _env(_stats(gold=0.0), _stats(gold=1000.0))._reward(done=False, won=False)
    assert terms["gold_growth"] == 0.0
    assert abs(reward) < 1.0


def test_growth_from_a_nonzero_base_is_still_relative() -> None:
    _, terms = _env(_stats(gold=1000.0), _stats(gold=2000.0))._reward(done=False, won=False)
    assert terms["gold_growth"] == pytest.approx(1.0)


def test_growth_from_a_tiny_base_is_capped() -> None:
    """A kill at 158 troops once took the army to ~1.25M in one step."""
    _, terms = _env(_stats(troops=158.0), _stats(troops=1_250_000.0))._reward(done=False, won=False)
    assert terms["army"] == pytest.approx(env_module.REL_CAP)


def test_tiles_from_zero_are_not_a_spike_either() -> None:
    _, terms = _env(_stats(tiles=0), _stats(tiles=52))._reward(done=False, won=False)
    assert terms["tiles"] == 0.0


def test_sending_up_to_the_target_is_free_and_beyond_it_costs() -> None:
    same = _stats()
    at_target, _ = _env(same, same, send_fraction=env_module.SEND_TARGET)._reward(done=False, won=False)
    nothing, _ = _env(same, same, send_fraction=0.0)._reward(done=False, won=False)
    everything, terms = _env(same, same, send_fraction=1.0)._reward(done=False, won=False)
    assert at_target == pytest.approx(nothing)
    assert terms["oversend"] == pytest.approx(1.0 - env_module.SEND_TARGET)
    assert everything == pytest.approx(nothing - env_module.SEND_COST * (1.0 - env_module.SEND_TARGET))


def test_a_big_attack_that_takes_enough_land_still_pays() -> None:
    """The cost is a trade-off, not a ban: doubling territory with an
    all-in attack is worth more than the oversend cost."""
    reward, _ = _env(_stats(tiles=100), _stats(tiles=200), send_fraction=1.0)._reward(done=False, won=False)
    assert reward > 0


def test_survival_bonus_only_while_alive_and_playing() -> None:
    same = _stats()
    alive, _ = _env(same, same)._reward(done=False, won=False)
    dead, _ = _env(same, same, alive=False)._reward(done=False, won=False)
    assert alive == pytest.approx(env_module.SURVIVAL_BONUS)
    assert dead == pytest.approx(0.0)


def test_terminal_rewards() -> None:
    same = _stats()
    won, _ = _env(same, same)._reward(done=True, won=True)
    lost, _ = _env(same, same, alive=False)._reward(done=True, won=False)
    assert won == pytest.approx(env_module.WIN_BONUS)
    assert lost == pytest.approx(-env_module.LOSS_PENALTY)


@pytest.mark.parametrize(
    ("intent", "expected"),
    [
        ({"type": "attack", "troops": 300.0}, 0.3),
        ({"type": "boat", "troops": 500.0}, 0.5),
        ({"type": "attack", "troops": 5000.0}, 1.0),  # capped
        ({"type": "attack", "troops": None}, 0.0),  # engine's default amount
        ({"type": "donate_troops", "troops": 900.0}, 0.0),  # not an attack
        (None, 0.0),
    ],
)
def test_send_fraction(intent: dict[str, object] | None, expected: float) -> None:
    env = _env(_stats(), _stats())
    assert env._send_fraction(intent) == pytest.approx(expected)
