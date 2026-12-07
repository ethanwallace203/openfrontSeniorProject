"""``OpenFrontEnv._reward``'s relative terms: growth from nothing scores 0
instead of a spike (gold starts every game at 0)."""

from __future__ import annotations

import pytest

pytest.importorskip("gymnasium")

from openfront_rl.env import OpenFrontEnv  # noqa: E402


def _stats(**overrides: float) -> dict[str, float]:
    stats = {"tiles": 50, "gold": 0.0, "troops": 1000.0, "allies": 0, "enemy_tiles": 500, "enemies_alive": 4}
    stats.update(overrides)
    return stats


def _env(prev: dict[str, float], now: dict[str, float]) -> OpenFrontEnv:
    """An env with no engine behind it: _reward only needs prev, the phase,
    the idle streak and _stats."""
    env = OpenFrontEnv.__new__(OpenFrontEnv)
    env.prev, env.phase, env.idle_streak = prev, 1, 0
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


def test_tiles_from_zero_are_not_a_spike_either() -> None:
    _, terms = _env(_stats(tiles=0), _stats(tiles=52))._reward(done=False, won=False)
    assert terms["tiles"] == 0.0
