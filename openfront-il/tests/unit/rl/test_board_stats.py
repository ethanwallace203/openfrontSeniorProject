"""``BoardStats``: the per-game board summary in the RL training log."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from openfront_rl.board_stats import BoardStats

ME = 1


def _player(
    small_id,
    kind="NATION",
    tiles=100,
    alive=True,
    troops=0.0,
    max_troops=None,
    traitor=False,
    name=None,
):
    return SimpleNamespace(
        smallID=small_id,
        type=kind,
        numTilesOwned=tiles if alive else 0,
        isAlive=alive,
        troops=troops,
        maxTroops=max_troops,
        isTraitor=traitor,
        username=name or f"p{small_id}",
    )


def _attack(target, attacker=ME, retreating=False):
    return SimpleNamespace(attackerSmallID=attacker, targetSmallID=target, retreating=retreating)


def _tick(players, attacks=(), units=(), alliances=()):
    return SimpleNamespace(
        players=list(players), attacks=list(attacks), units=list(units), alliances=list(alliances)
    )


def _start(players, attacks=()):
    return BoardStats.start(_tick(players, attacks), ME, land_tiles=1000, reserve=0.3)


def test_kills_need_an_attack_on_the_player_when_it_died() -> None:
    stats = _start(
        [_player(ME, "HUMAN"), _player(2), _player(3, "BOT"), _player(4)], attacks=[_attack(2)]
    )
    # 2 dies while the agent attacks it; 3 dies to someone else; then the
    # agent starts attacking 4 and it dies the same step.
    stats.observe(
        _tick(
            [
                _player(ME, "HUMAN"),
                _player(2, alive=False),
                _player(3, "BOT", alive=False),
                _player(4),
            ],
            attacks=[_attack(3, attacker=4)],
        ),
        0.0,
    )
    stats.observe(
        _tick(
            [
                _player(ME, "HUMAN"),
                _player(2, alive=False),
                _player(3, "BOT", alive=False),
                _player(4, alive=False),
            ],
            attacks=[_attack(4)],
        ),
        0.0,
    )
    assert stats.kills == {"nations": 2}
    assert stats.eliminated == {"nations": 2, "tribes": 1}
    assert "kills 2 (2 nations)" in stats._combat_line()


def test_a_death_counts_once() -> None:
    stats = _start([_player(ME, "HUMAN"), _player(2)], attacks=[_attack(2)])
    dead = _tick([_player(ME, "HUMAN"), _player(2, alive=False)], attacks=[_attack(2)])
    stats.observe(dead, 0.0)
    stats.observe(dead, 0.0)
    assert sum(stats.eliminated.values()) == 1


def test_army_level_and_time_below_the_reserve() -> None:
    stats = _start([_player(ME, "HUMAN")])
    for troops in (10.0, 50.0):  # 10% and 50% of max
        stats.observe(_tick([_player(ME, "HUMAN", troops=troops, max_troops=100.0)]), 0.25)
    line = stats._army_line()
    assert stats.army_level_sum / stats.army_level_steps == pytest.approx(0.3)
    assert "avg level 30%" in line and "reserve 50% of the time" in line
    assert "reserve cost -0.50" in line


def test_army_line_without_the_engine_cap() -> None:
    stats = _start([_player(ME, "HUMAN")])
    stats.observe(_tick([_player(ME, "HUMAN", troops=10.0)]), 0.0)
    assert "no data" in stats._army_line()


def test_board_line_shows_shares_rank_tribes_and_peak() -> None:
    stats = _start([_player(ME, "HUMAN")])
    stats.observe(_tick([_player(ME, "HUMAN", tiles=400)]), 0.0)
    end = _tick(
        [
            _player(ME, "HUMAN", tiles=300),
            _player(2, tiles=500, name="Big Nation"),
            _player(3, "BOT", tiles=50),
            _player(4, "BOT", alive=False),
        ]
    )
    line = stats._board_line(end)
    assert "me 30% (#2)" in line
    assert "Big Nation 50%" in line
    assert "tribes 5% (1/2 alive)" in line
    assert "unowned 15%" in line
    assert "peak 40% at step 1" in line


def test_buildings_and_diplomacy() -> None:
    stats = _start([_player(ME, "HUMAN")])
    stats.observe(_tick([_player(ME, "HUMAN", traitor=True)]), 0.0)
    stats.observe(_tick([_player(ME, "HUMAN")]), 0.0)
    units = [
        SimpleNamespace(ownerSmallID=ME, type="City", level=2),
        SimpleNamespace(ownerSmallID=ME, type="City", level=1),
        SimpleNamespace(ownerSmallID=ME, type="Transport", level=1),  # not a building
        SimpleNamespace(ownerSmallID=2, type="Port", level=1),  # not ours
    ]
    alliances = [SimpleNamespace(requestorSmallID=2, recipientSmallID=ME)]
    lines = stats.summary(
        _tick([_player(ME, "HUMAN")], units=units, alliances=alliances), gold=1234.0
    )
    assert "gold 1234 | buildings: City 2 (lvl 3)" in lines[3]
    assert "allies at end 1 | traitor 50% of the game" in lines[4]
