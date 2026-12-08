"""What happened on the board in one RL game, for the training log.

The env feeds it every step (``observe``) and asks for a summary at the
end (``summary``). Display only: nothing here affects the reward.

Per game it reports:
  board      every player's share of the land at the end (nations by name,
             tribes together), the agent's rank, and its peak share
  combat     enemies the agent eliminated (it had an attack on them the
             step they died) out of everyone eliminated, by player type
  army       average troops / max troops, how often it sat below the
             reserve line, and the total reserve cost it paid
  economy    gold at the end and the buildings it owned
  diplomacy  allies at the end and how often it was a traitor
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# Unit types (engine strings, Game.ts UnitType) that count as buildings.
BUILDINGS = ("City", "Port", "Factory", "Defense Post", "Missile Silo", "SAM Launcher")

_TYPE_NAMES = {"NATION": "nations", "BOT": "tribes", "HUMAN": "humans"}


def _attack_targets(tick: Any, viewer: int) -> set[int]:
    """smallIDs of the players the agent has an attack on (not retreating)."""
    return {
        a.targetSmallID
        for a in tick.attacks
        if a.attackerSmallID == viewer and not a.retreating and a.targetSmallID
    }


@dataclass
class BoardStats:
    viewer: int = 0
    land_tiles: int = 1
    reserve: float = 0.3
    steps: int = 0
    army_level_sum: float = 0.0
    army_level_steps: int = 0
    below_reserve_steps: int = 0
    reserve_cost: float = 0.0
    traitor_steps: int = 0
    peak_share: float = 0.0
    peak_step: int = 0
    kills: Counter[str] = field(default_factory=Counter)
    eliminated: Counter[str] = field(default_factory=Counter)
    _alive: dict[int, str] = field(default_factory=dict)  # smallID -> type
    _attacking: set[int] = field(default_factory=set)

    @classmethod
    def start(cls, tick: Any, viewer: int, land_tiles: int, reserve: float) -> BoardStats:
        stats = cls(viewer=viewer, land_tiles=max(land_tiles, 1), reserve=reserve)
        stats._alive = {
            p.smallID: p.type for p in tick.players if p.isAlive and p.smallID != viewer
        }
        stats._attacking = _attack_targets(tick, viewer)
        return stats

    def observe(self, tick: Any, reserve_cost: float) -> None:
        """One step, after the engine advanced. ``reserve_cost``: what the
        reward charged this step for attacking below the reserve."""
        self.steps += 1
        self.reserve_cost += reserve_cost
        me = next((p for p in tick.players if p.smallID == self.viewer), None)

        if me is not None and me.isAlive:
            share = me.numTilesOwned / self.land_tiles
            if share > self.peak_share:
                self.peak_share, self.peak_step = share, self.steps
            max_troops = getattr(me, "maxTroops", None)
            if max_troops:
                level = me.troops / max_troops
                self.army_level_sum += level
                self.army_level_steps += 1
                self.below_reserve_steps += level < self.reserve
            self.traitor_steps += bool(me.isTraitor)

        # Eliminations this step. The agent gets the kill if it had an attack
        # on them going into the step or coming out of it.
        attacking = self._attacking | _attack_targets(tick, self.viewer)
        still_alive = {p.smallID for p in tick.players if p.isAlive}
        for small_id, kind in list(self._alive.items()):
            if small_id in still_alive:
                continue
            name = _TYPE_NAMES.get(kind, kind.lower())
            self.eliminated[name] += 1
            if small_id in attacking:
                self.kills[name] += 1
            del self._alive[small_id]
        self._attacking = _attack_targets(tick, self.viewer)

    def summary(self, tick: Any, gold: float) -> list[str]:
        """Log lines for the game, from the final tick."""
        return [
            self._board_line(tick),
            self._combat_line(),
            self._army_line(),
            self._economy_line(tick, gold),
            self._diplomacy_line(tick),
        ]

    # ------------------------------------------------------------------ lines

    def _board_line(self, tick: Any) -> str:
        def pct(tiles: int) -> str:
            return f"{100 * tiles / self.land_tiles:.0f}%"

        players = sorted(tick.players, key=lambda p: -p.numTilesOwned)
        mine = next((p.numTilesOwned for p in players if p.smallID == self.viewer), 0)
        rank = 1 + sum(1 for p in players if p.smallID != self.viewer and p.numTilesOwned > mine)
        parts = [f"me {pct(mine)} (#{rank})"]
        tribes = [p for p in players if p.type == "BOT"]
        for p in players:
            if p.smallID == self.viewer or p.type == "BOT" or p.numTilesOwned == 0:
                continue
            parts.append(f"{p.username[:14]} {pct(p.numTilesOwned)}")
        if tribes:
            alive = sum(1 for p in tribes if p.isAlive)
            parts.append(
                f"tribes {pct(sum(p.numTilesOwned for p in tribes))} ({alive}/{len(tribes)} alive)"
            )
        unowned = max(0, self.land_tiles - sum(p.numTilesOwned for p in players))
        parts.append(f"unowned {pct(unowned)}")
        peak = f"peak {100 * self.peak_share:.0f}% at step {self.peak_step}"
        return f"  board: {' | '.join(parts)} | {peak}"

    def _combat_line(self) -> str:
        def counts(c: Counter[str]) -> str:
            return ", ".join(f"{n} {kind}" for kind, n in sorted(c.items())) or "none"

        total_kills, total_dead = sum(self.kills.values()), sum(self.eliminated.values())
        return (
            f"  combat: kills {total_kills} ({counts(self.kills)}) "
            f"| eliminated overall {total_dead} ({counts(self.eliminated)})"
        )

    def _army_line(self) -> str:
        if not self.army_level_steps:
            return "  army: no data (engine without maxTroops)"
        avg = self.army_level_sum / self.army_level_steps
        below = self.below_reserve_steps / self.army_level_steps
        return (
            f"  army: avg level {100 * avg:.0f}% of max | below the {100 * self.reserve:.0f}% "
            f"reserve {100 * below:.0f}% of the time | reserve cost {-self.reserve_cost:+.2f}"
        )

    def _economy_line(self, tick: Any, gold: float) -> str:
        built: Counter[str] = Counter()
        levels: Counter[str] = Counter()
        for u in tick.units:
            if u.ownerSmallID == self.viewer and u.type in BUILDINGS:
                built[u.type] += 1
                levels[u.type] += max(1, int(u.level))
        parts = []
        for kind in BUILDINGS:
            if built[kind]:
                extra = f" (lvl {levels[kind]})" if levels[kind] > built[kind] else ""
                parts.append(f"{kind} {built[kind]}{extra}")
        return f"  economy: gold {gold:.0f} | buildings: {', '.join(parts) or 'none'}"

    def _diplomacy_line(self, tick: Any) -> str:
        allies = sum(
            1 for a in tick.alliances if self.viewer in (a.requestorSmallID, a.recipientSmallID)
        )
        traitor = self.traitor_steps / max(self.steps, 1)
        return f"  diplomacy: allies at end {allies} | traitor {100 * traitor:.0f}% of the game"
