import gymnasium as gym
from openfront_il.agent.live_game import LiveGame, AGENT_CLIENT_ID  # adjust to the real filename
from openfront_il.features.observation_encoder import (
    encode_observation, encode_player_candidates, encode_candidate_cells,
    decode_terrain)
from openfront_il.features.action_encoder import encode_legality_mask

# ---------------------------------------------------------------- reward tuning
# Every term below is computed in every phase. The phase only changes how much
# each one is worth. All numbers are starting guesses: log them per phase
# (see info["phase"] / info["reward_terms"]) and adjust after watching games.
#
# Terms (all are per-step changes, so passive growth is mostly handled by the
# baseline subtraction in rl_train.py):
#   tiles         relative growth in tiles owned
#   gold_spent    fraction of gold spent this step (spending = building/acting)
#   gold_growth   relative growth in gold (only increases count)
#   allies        number of new alliances this step
#   army          relative growth in troops (only increases count)
#   enemy_damage  relative drop in the tiles owned by enemies
#   kills         number of enemies that died this step (approximate: it also
#                 counts deaths the agent did not cause)
PHASE_WEIGHTS = {
    1: dict(tiles=1.0, gold_spent=0.1, gold_growth=0.5, allies=0.05, army=0.05, enemy_damage=0.05, kills=0.0),
    2: dict(tiles=0.5, gold_spent=0.1, gold_growth=0.3, allies=0.5,  army=0.5,  enemy_damage=0.1,  kills=0.1),
    3: dict(tiles=0.3, gold_spent=0.05, gold_growth=0.1, allies=0.1, army=0.2,  enemy_damage=1.0,  kills=2.0),
}

# Terminal rewards, same in every phase. Sized against a whole game's growth
# rewards (+10 to +80 per game measured): at 1.0 / 0.5 they were noise, and
# the agent learned to spam attacks for growth and die (80 losses of 80).
WIN_BONUS = 30.0
LOSS_PENALTY = 10.0     # eliminated, or someone else won

# Per step the agent is still alive, so dying at step 66 scores worse than
# dying at step 873 even before it can win.
SURVIVAL_BONUS = 0.02

# Troops sent per attack/boat, as a fraction of the troops the agent had.
# Sending up to SEND_TARGET is free; each 1.0 of fraction beyond it costs
# SEND_COST (all troops: -0.7). Troop regrowth peaks with the army around
# 42% of its maximum, so staying near 30% per attack keeps it regrowing
# fast. It's a cost, not a ban: a big attack that kills an enemy or takes
# a lot of land earns more than it costs (enemy_damage, kills, tiles).
SEND_TARGET = 0.30
SEND_COST = 1.0
_SEND_ACTIONS = ("attack", "boat")

# Largest relative change (tiles, gold, troops, enemy tiles) one step can
# count: 1.0 = doubling. See _reward's rel().
REL_CAP = 1.0

IDLE_LIMIT = 15        # noops in a row allowed before punishing
IDLE_COST = 0.02        # penalty per noop beyond the limit
IDLE_COST_CAP = 20      # stop growing the penalty after this many extra noops

# Phase boundaries
LAND_CUTOFF = 0.02      # phase 2 starts when <= 2% of land is unowned
_IS_LAND_BIT = 7        # terrain byte layout, same as observation_encoder


class OpenFrontEnv(gym.Env):
    """``encode_observations=False``: reset/step return ``None`` instead of an
    encoded observation. For callers that encode the tick themselves (as
    rl_train.py does through PolicyAgent.build_inputs) — encoding is
    whole-map work, so doing it here too would double its cost every step."""

    def __init__(self, map="Onion", bots=4, ticks_per_step=10, cell_factor=8,
                 encode_observations=True, difficulty="Medium", nations=None):
        self.game = LiveGame()
        self.map, self.bots = map, bots
        # Opponent strength. reset(options={"difficulty": ..., "nations": ...})
        # overrides them for that game and the ones after it. nations: a
        # count, "default", "disabled", or None (the engine's default).
        self.difficulty, self.nations = difficulty, nations
        self.send_fraction = 0.0
        self.ticks_per_step = ticks_per_step
        self.cell_factor = cell_factor
        self.encode_observations = encode_observations
        self.phase = 1
        self.idle_streak = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            self.difficulty = options.get("difficulty", self.difficulty)
            self.nations = options.get("nations", self.nations)
        self.game.reset(map=self.map, bots=self.bots,
                        seed=None if seed is None else str(seed),
                        difficulty=self.difficulty, nations=self.nations,
                        snapshot_every=self.ticks_per_step)
        self.viewer = self.game.agent.smallID

        # Total land tiles never change, so count them once per game.
        terrain = decode_terrain(self.game.header)
        self.land_tiles = int(((terrain >> _IS_LAND_BIT) & 1).sum())

        self.has_bots = any(p.type == "BOT" for p in self.game.tick.players)
        self.phase = 1
        self.idle_streak = 0
        self.prev = self._stats()
        return (self._observe() if self.encode_observations else None), {}

    def step(self, intent):  # intent: dict from decode_action, or None
        # Idle counter: consecutive steps with no action. Any action resets it.
        self.idle_streak = self.idle_streak + 1 if intent is None else 0
        self.send_fraction = self._send_fraction(intent)

        self.game.step([intent] if intent else [], self.ticks_per_step)
        done = self.game.is_done
        won = self.game.agent_won
        reward, terms = self._reward(done, won)
        observe = self.encode_observations and self.game.agent_alive
        obs = self._observe() if observe else None
        info = {"won": won, "phase": self.phase,
                "idle_streak": self.idle_streak, "reward_terms": terms}
        return obs, reward, done, False, info

    def _observe(self):
        h, t, v = self.game.header, self.game.tick, self.viewer
        spatial, flat = encode_observation(h, t, v)
        ids, feats = encode_player_candidates(h, t, v)
        cells = encode_candidate_cells(h, t, v, ids, self.cell_factor)
        legality = t.legal[AGENT_CLIENT_ID]
        mask = encode_legality_mask(legality, spawn_phase=t.spawnPhase,
                                    viewer_num_tiles_owned=self.game.agent.numTilesOwned)
        return {"spatial": spatial, "flat": flat, "cand_ids": ids,
                "cand_feats": feats, "cand_cells": cells,
                "legal_actions": mask, "legality": legality}

    # ------------------------------------------------------------------ state

    def _send_fraction(self, intent):
        """Fraction of the agent's troops an attack/boat intent sends; 0 for
        anything else, or when the amount is left to the engine (None)."""
        if not intent or intent.get("type") not in _SEND_ACTIONS:
            return 0.0
        sent, agent = intent.get("troops"), self.game.agent
        if sent is None or agent is None or agent.troops <= 0:
            return 0.0
        return min(float(sent) / float(agent.troops), 1.0)

    def _stats(self):
        """Snapshot of the numbers the reward compares from step to step."""
        tick, me = self.game.tick, self.viewer
        agent = self.game.agent  # None if the agent was eliminated

        allied = set()
        for a in tick.alliances:
            if a.requestorSmallID == me:
                allied.add(a.recipientSmallID)
            elif a.recipientSmallID == me:
                allied.add(a.requestorSmallID)

        enemy_tiles, enemies_alive = 0, 0
        for p in tick.players:
            if p.smallID == me or not p.isAlive or p.smallID in allied:
                continue
            enemies_alive += 1
            enemy_tiles += p.numTilesOwned

        return {
            "tiles": 0 if agent is None else agent.numTilesOwned,
            "gold": 0.0 if agent is None else float(agent.gold),
            "troops": 0.0 if agent is None else float(agent.troops),
            "allies": len(allied),
            "enemy_tiles": enemy_tiles,
            "enemies_alive": enemies_alive,
        }

    def _update_phase(self):
        """1: wildlands left. 2: wildlands gone. 3: all tribes (bots) dead.
        Only ever moves forward, so the phase can't flicker back."""
        players = self.game.tick.players
        owned = sum(p.numTilesOwned for p in players)
        neutral_frac = max(0, self.land_tiles - owned) / max(self.land_tiles, 1)
        bots_alive = sum(1 for p in players if p.type == "BOT" and p.isAlive)

        if self.has_bots and bots_alive == 0:
            detected = 3
        elif neutral_frac <= LAND_CUTOFF:
            detected = 2
        else:
            detected = 1
        self.phase = max(self.phase, detected)

    # ----------------------------------------------------------------- reward

    def _reward(self, done, won):
        now, prev = self._stats(), self.prev
        self._update_phase()

        def rel(a, b):
            """Relative change, capped at +/-REL_CAP; 0 when there's nothing
            to grow from. Gold starts every game at 0, so dividing by
            max(b, 1) turned the first income (0 -> 1000) into a +1000 term
            (+500 reward). Small bases spike the same way: measured, a kill
            at 158 troops took the army to ~1.25M in one step, a +7914 army
            term (+3958 reward) that outweighed the rest of the game. Real
            growth stays under the cap; kills have their own term."""
            if b <= 0:
                return 0.0
            return max(-REL_CAP, min(REL_CAP, (a - b) / b))

        terms = {
            "tiles": rel(now["tiles"], prev["tiles"]),
            "gold_spent": max(0.0, prev["gold"] - now["gold"]) / max(prev["gold"], 1.0),
            "gold_growth": max(0.0, rel(now["gold"], prev["gold"])),
            "allies": float(max(0, now["allies"] - prev["allies"])),
            "army": max(0.0, rel(now["troops"], prev["troops"])),
            "enemy_damage": max(0.0, -rel(now["enemy_tiles"], prev["enemy_tiles"])),
            "kills": float(max(0, prev["enemies_alive"] - now["enemies_alive"])),
        }
        weights = PHASE_WEIGHTS[self.phase]
        reward = sum(weights[k] * v for k, v in terms.items())

        # Punish long stretches of doing nothing. Starts once the streak
        # passes IDLE_LIMIT and grows with each extra noop (capped).
        if self.idle_streak > IDLE_LIMIT:
            extra = min(self.idle_streak - IDLE_LIMIT, IDLE_COST_CAP)
            reward -= IDLE_COST * extra

        # Oversized attacks: free up to SEND_TARGET, a cost beyond it.
        oversend = max(0.0, self.send_fraction - SEND_TARGET)
        terms["oversend"] = oversend
        reward -= SEND_COST * oversend

        # Staying alive (ended games get the terminal reward instead).
        alive = self.game.agent is not None and not done
        terms["alive"] = float(alive)
        if alive:
            reward += SURVIVAL_BONUS

        # Same terminal reward in every phase.
        if done:
            reward += WIN_BONUS if won else -LOSS_PENALTY

        self.prev = now
        return reward, terms

    def close(self):
        self.game.close()