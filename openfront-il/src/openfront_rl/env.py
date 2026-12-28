import math

import gymnasium as gym

from openfront_il.agent.live_game import AGENT_CLIENT_ID, LiveGame  # adjust to the real filename
from openfront_il.features.action_encoder import encode_legality_mask
from openfront_il.features.observation_encoder import (
    decode_terrain,
    encode_candidate_cells,
    encode_observation,
    encode_player_candidates,
)
from openfront_rl.board_stats import BoardStats, attack_targets

# ---------------------------------------------------------------- reward tuning
# Every term below is computed in every phase. The phase only changes how much
# each one is worth. All numbers are starting guesses: log them per phase
# (see info["phase"] / info["reward_terms"]) and adjust after watching games.
#
# Terms (all are per-step changes, so passive growth is mostly handled by the
# baseline subtraction in rl_train.py):
#   tiles         log change in tiles owned (losses count too)
#   gold          log change in GOLD_FLOOR + gold (spending counts as a
#                 drop). Was two terms, gold_spent (pays for spending) and
#                 gold_growth (pays for regrowth, increases only): build ->
#                 regrow -> build paid on both sides every cycle, and passive
#                 games that sat and built scored +8 on a loss and +48 at
#                 29% of the map. A log change adds up to log(end / start)
#                 over a game, so spending and regrowing nets zero.
#   allies        number of new alliances this step
#   army          log change in troops (losses count too)
#   enemy_damage  relative drop in the tiles owned by enemies
#   kills         number of enemies that died this step (approximate: it also
#                 counts deaths the agent did not cause)
PHASE_WEIGHTS = {
    1: dict(tiles=1.0, gold=0.5, allies=0.05, army=0.05, enemy_damage=0.05, kills=0.0),
    2: dict(tiles=0.5, gold=0.3, allies=0.5, army=0.5, enemy_damage=0.1, kills=0.1),
    3: dict(tiles=0.3, gold=0.1, allies=0.1, army=0.2, enemy_damage=1.0, kills=2.0),
}

# Added to gold before taking the log, so going from 0 gold (every game
# starts there) or spending down to ~0 isn't an unbounded swing.
GOLD_FLOOR = 10_000.0

# Terminal rewards, same in every phase. Sized against a whole game's growth
# rewards (+10 to +80 per game measured): at 1.0 / 0.5 they were noise, and
# the agent learned to spam attacks for growth and die (80 losses of 80).
#
# Order of outcomes, best first: win > step cap with more of the map >
# step cap with less > loss. Measured before this ordering: a
# game that clung on at 426 tiles to the step cap scored +101.7, more than
# any win (+59 to +62), and losses at 0 tiles still scored +18 to +52.
#   win             WIN_BONUS + the survival bonus for the steps left, so
#                   winning early is never worth less than hanging on
#   loss            -LOSS_PENALTY, and the survival bonus it collected is
#                   taken back
#   step cap        keeps the survival bonus in proportion to how close it
#                   got to winning: its share of the map / WIN_SHARE (all
#                   of it only at WIN_SHARE, even as the largest). All-or-nothing scored 48% vs 52%
#                   the same as 5% vs 80%; measured against the leader's
#                   land instead, a 31% vs 40% stalemate kept 78% (+40.6,
#                   almost half a win).
WIN_SHARE = 0.8         # the engine's win condition: 80% of the land
WIN_BONUS = 30.0
LOSS_PENALTY = 30.0     # eliminated, or someone else won

# Per step the agent is still alive (see the outcomes above for when it's
# kept), so a long game played well scores more than a short one.
SURVIVAL_BONUS = 0.02

# Troop reserve. Regrowth per tick in the engine (Config.ts
# troopIncreaseRate) is (10 + troops^0.73 / 4) * (1 - troops / max), which
# peaks with the army at 0.73 / 1.73 = 42% of its maximum; at 30% it still
# grows at 94% of that peak, and it falls off fast below. So keep at least
# RESERVE of max troops at home. Attacks/boats that send troops from below
# that line pay RESERVE_COST per reserve's worth sent (draining a full
# reserve to 0: -RESERVE_COST). Only what an attack itself takes below the
# line counts, so a small army early on isn't punished for being small,
# but a string of attacks that keeps the army drained pays for each one.
# A cost, not a ban: a big attack that kills an enemy or takes a lot of
# land earns more than it costs (enemy_damage, kills, tiles).
# 1.5 from 0.5: at 0.5 a game below the line 81% of the time paid only
# -23.5 over ~1950 steps, less than the land the attacks took.
RESERVE = 0.30
RESERVE_COST = 1.5
# Per-game cap (see _charge): the one cost that had none, a Medium game
# paid -84 of it (-128 in all), drowning every other signal.
RESERVE_COST_CAP = 25.0
_SEND_ACTIONS = ("attack", "boat")

# Decisive attacks instead of ~1000 small ones a game. Nations only attack
# when provoked, so a small attack on one takes a sliver of land and starts
# a war that drains the army for hundreds of steps.
#   ATTACK_COST     every attack on a nation (or human) and every boat:
#                   fewer, bigger ones. Attacks on tribes and unclaimed land
#                   are free: charged too, the agent expanded slowly at the
#                   start and the nations took all 4 tribes (0 kills).
#   PROVOKE_COST    an attack that starts a war with a nation (no attack
#                   either way between them going into the step) and is
#                   smaller than PROVOKE_RATIO of the nation's troops,
#                   scaled by how far short it falls (a token attack costs
#                   nearly all of it). Tribes are free, and so is
#                   reinforcing a war already on: charged on every small
#                   attack on a nation, a game that ended at the step cap
#                   as the largest (75% of the map) scored -526, far below
#                   any loss.
#   NATION_KILL     a nation that died while the agent was attacking it
#   BUILDUP_LEVEL   noops while the army is below this share of max troops
#                   don't count toward the idle cost: waiting to build up
#                   for a big attack is the point, not stalling. Only in
#                   phase 3 (tribes gone): while there's unclaimed land or
#                   tribes to take, the army is always small, so this made
#                   waiting free through the land grab, and Medium nations
#                   won it (55% noops, peak ~35%, the nation at 80% by step
#                   ~500).
#   FULL_ARMY_LEVEL at or above this share of max troops, any step without
#                   an attack or boat counts toward the idle cost, not just
#                   noops: a full army barely regrows, so sitting on one
#                   wastes it. Measured without it: games that took 12-29%
#                   of the map early, then sat ~1400 steps at 86-91% of max
#                   troops, building (which reset the idle count).
#                   Only an attack/boat sending at least REAL_ATTACK_SHARE
#                   of its troops counts: with any attack counting, games
#                   sat at 31-34% of the map for ~1600 steps making 550-620
#                   small attacks that gained nothing.
# The attack and provocation costs stop at a per-game cap (*_CAP), so they
# can never outweigh how the game ended (WIN_BONUS, LOSS_PENALTY).
ATTACK_COST = 0.02
ATTACK_COST_CAP = 10.0
PROVOKE_COST = 1.0
PROVOKE_COST_CAP = 15.0
PROVOKE_RATIO = 0.5
NATION_KILL_BONUS = 10.0
BUILDUP_LEVEL = 0.6
FULL_ARMY_LEVEL = 0.9
REAL_ATTACK_SHARE = 0.25

# Diplomacy. Breaking an alliance makes the agent a traitor (a defense
# penalty, and nations turn on it); measured, it sent 15-53 breakAlliance
# intents a game and was a traitor for 28-56% of it. Every break is
# charged, including ones with no alliance to break, so the spam stops too.
# Tribes (bots) are weak and get eaten anyway: an alliance with one only
# stops the agent taking their land, so asking one costs too.
BREAK_ALLIANCE_COST = 2.0
TRIBE_ALLIANCE_COST = 0.5
_ALLIANCE_ASKS = ("allianceRequest", "allianceExtension")

# Buildings, judged by what the agent starts building (a new unit of its
# own under construction; captured buildings don't count). Cities raise
# max troops by 250k per level and the first three are the cheap ones
# (125k, 250k, 500k; then 1M each, Config.ts unitInfo), so they pay the
# most.
#
# Defense posts: at most one per DEFENSE_POST_SHARE of the map it owns
# (defense_posts_allowed). Not a reward term: rl_train.py masks building
# one past the allowance. Measured: with a cost only when nothing was
# attacking it, 26-39 posts a game (some attack is almost always coming
# in); with -1 per post past the allowance, 88-122 posts, and wins at
# 80% of the map scored -5 to -61.
#
# Only the first BONUS_CITIES cities pay: uncapped, 57-63 cities a game
# were worth ~+30, and a loss with 33 cities scored +26.8.
CITY_BONUS_FIRST = 2.0      # each of the first CHEAP_CITIES cities built
CITY_BONUS_LATER = 0.5      # each city after that, up to BONUS_CITIES
CHEAP_CITIES = 3
BONUS_CITIES = 10
DEFENSE_POST_SHARE = 0.05


def defense_posts_allowed(tiles, land_tiles):
    """How many defense posts the agent may own with ``tiles`` of the
    map's ``land_tiles``: one per DEFENSE_POST_SHARE, at least one."""
    return max(1, int(tiles / max(land_tiles, 1) / DEFENSE_POST_SHARE))

# Largest relative change (gold, enemy tiles) one step can count: 1.0 =
# doubling. Tiles and troops use log changes capped at the same doubling,
# LOG_CAP. See _reward's rel() and logchange().
REL_CAP = 1.0
LOG_CAP = math.log(1.0 + REL_CAP)

IDLE_LIMIT = 15        # noops in a row allowed before punishing
IDLE_COST = 0.02        # penalty per noop beyond the limit
IDLE_COST_CAP = 20      # stop growing the penalty after this many extra noops
# Per-game cap on the idle cost (see _charge), so it can't outweigh how the
# game ended: with the full-army rule, ~1400 idle steps at up to 0.4 each
# would be ~-500.
IDLE_COST_GAME_CAP = 20.0

# Phase boundaries
LAND_CUTOFF = 0.02      # phase 2 starts when <= 2% of land is unowned
_IS_LAND_BIT = 7        # terrain byte layout, same as observation_encoder


def _no_events():
    return {"alliances_broken": 0, "tribe_alliance_asks": 0,
            "cities_built": 0, "attacks_sent": 0, "provocation": 0.0, "nations_killed": 0}


class OpenFrontEnv(gym.Env):
    """``encode_observations=False``: reset/step return ``None`` instead of an
    encoded observation. For callers that encode the tick themselves (as
    rl_train.py does through PolicyAgent.build_inputs) — encoding is
    whole-map work, so doing it here too would double its cost every step."""

    def __init__(self, map="Onion", bots=4, ticks_per_step=10, cell_factor=8,
                 encode_observations=True, difficulty="Medium", nations=None,
                 max_steps=None):
        self.game = LiveGame()
        self.map, self.bots = map, bots
        # Opponent strength. reset(options={"difficulty": ..., "nations": ...})
        # overrides them for that game and the ones after it. nations: a
        # count, "default", "disabled", or None (the engine's default).
        self.difficulty, self.nations = difficulty, nations
        # Step cap: step() reports truncated on the last step, and the
        # terminal rewards need it (see WIN_BONUS). None: no cap.
        self.max_steps = max_steps
        self.steps = 0
        self.survival_paid = 0.0
        self.reserve_breach = 0.0
        self.reserve_charged = 0.0  # this step's reserve cost, after the cap
        self.events = _no_events()
        self.cities_built = 0
        self.costs_paid = {}  # per-game totals of the capped costs (_charge)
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
        self.steps = 0
        self.survival_paid = 0.0
        self.reserve_breach = 0.0
        self.reserve_charged = 0.0
        self.events = _no_events()
        self.cities_built = 0
        self.costs_paid = {}
        self.prev = self._stats()
        self.board = BoardStats.start(self.game.tick, self.viewer, self.land_tiles, RESERVE)
        return (self._observe() if self.encode_observations else None), {}

    def step(self, intent):  # intent: dict from decode_action, or None
        # Idle counter: consecutive idle steps (see _is_idle).
        self.idle_streak = self.idle_streak + 1 if self._is_idle(intent) else 0
        self.reserve_breach = self._reserve_breach(intent)
        before = self.game.tick
        own_units = self._own_unit_ids(before)

        self.game.step([intent] if intent else [], self.ticks_per_step)
        self.steps += 1
        self.events = self._events(intent, before, own_units)
        done = self.game.is_done
        won = self.game.agent_won
        truncated = (not done and self.max_steps is not None
                     and self.steps >= self.max_steps)
        reward, terms = self._reward(done, won, truncated)
        self.board.observe(self.game.tick, self.reserve_charged)
        observe = self.encode_observations and self.game.agent_alive
        obs = self._observe() if observe else None
        info = {"won": won, "phase": self.phase,
                "idle_streak": self.idle_streak, "reward_terms": terms}
        return obs, reward, done, truncated, info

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

    def _own_unit_ids(self, tick):
        return {u.id for u in tick.units if u.ownerSmallID == self.viewer}

    def _events(self, intent, before, own_units_before):
        """What the agent did this step that the diplomacy and building
        terms judge. ``before``: the tick the intent was chosen on."""
        events = _no_events()
        kind = (intent or {}).get("type")
        if kind == "breakAlliance":
            events["alliances_broken"] = 1
        elif kind in _ALLIANCE_ASKS:
            recipient = intent.get("recipient")
            target = next((p for p in before.players if p.id == recipient), None)
            if target is not None and target.type == "BOT":
                events["tribe_alliance_asks"] = 1
        elif kind == "attack":
            target = next((p for p in before.players if p.id == intent.get("targetID")), None)
            # Tribes and unclaimed land (no target player) are free.
            if target is not None and target.type != "BOT":
                events["attacks_sent"] = 1
            events["provocation"] = self._provocation(intent, before)
        elif kind == "boat":
            events["attacks_sent"] = 1  # landing tile's owner isn't known here

        tick = self.game.tick
        events["nations_killed"] = self._nations_killed(before, tick)

        # New cities of its own, still under construction: ones it started,
        # not ones it captured.
        events["cities_built"] = sum(
            1 for u in tick.units
            if u.ownerSmallID == self.viewer and u.id not in own_units_before
            and u.isUnderConstruction and u.type == "City")
        return events

    def _provocation(self, intent, before):
        """How weak an attack that starts a war with a nation is against the
        nation's army: 0 at PROVOKE_RATIO of its troops or more, up to 1 for
        a token attack. 0 for tribes, terra nullius, the engine's default
        amount (None), or a nation it's already at war with."""
        target = next((p for p in before.players if p.id == intent.get("targetID")), None)
        sent = intent.get("troops")
        if target is None or target.type != "NATION" or sent is None:
            return 0.0
        pair = {self.viewer, target.smallID}
        if any({a.attackerSmallID, a.targetSmallID} == pair for a in before.attacks):
            return 0.0  # already at war: reinforcing, not provoking
        me = next((p for p in before.players if p.smallID == self.viewer), None)
        if me is not None:
            sent = min(float(sent), float(me.troops))  # can't send more than it has
        enough = PROVOKE_RATIO * float(target.troops)
        if enough <= 0:
            return 0.0
        return max(0.0, 1.0 - float(sent) / enough)

    def _nations_killed(self, before, tick):
        """Nations that died this step while the agent had an attack on
        them, going into the step or coming out of it (as board_stats)."""
        attacking = attack_targets(before, self.viewer) | attack_targets(tick, self.viewer)
        alive_now = {p.smallID for p in tick.players if p.isAlive}
        return sum(1 for p in before.players
                   if p.type == "NATION" and p.isAlive and p.smallID != self.viewer
                   and p.smallID not in alive_now and p.smallID in attacking)

    def _army_level(self):
        """Troops as a share of the engine's max; None when unknown."""
        agent = self.game.agent
        if agent is None or not agent.maxTroops:
            return None
        return float(agent.troops) / float(agent.maxTroops)

    def _building_up(self):
        """Whether waiting is building up: the army below BUILDUP_LEVEL of
        the engine's max, once the tribes are gone (phase 3)."""
        level = self._army_level()
        return self.phase >= 3 and level is not None and level < BUILDUP_LEVEL

    def _is_idle(self, intent):
        """Whether this step counts toward the idle cost. With a full army
        (FULL_ARMY_LEVEL) anything but a real attack or boat (sending at
        least REAL_ATTACK_SHARE of its troops) is idle; otherwise any
        attack or boat counts as acting, and only a noop is idle, and not
        while the army builds up (BUILDUP_LEVEL, phase 3 only)."""
        sends = intent is not None and intent.get("type") in _SEND_ACTIONS
        level = self._army_level()
        if level is not None and level >= FULL_ARMY_LEVEL:
            return not (sends and self._real_attack(intent))
        if sends:
            return False
        return intent is None and not self._building_up()

    def _real_attack(self, intent):
        """Whether an attack/boat sends at least REAL_ATTACK_SHARE of the
        army. The engine's default amount (None) doesn't count."""
        sent, agent = intent.get("troops"), self.game.agent
        if sent is None or agent is None or agent.troops <= 0:
            return False
        return float(sent) >= REAL_ATTACK_SHARE * float(agent.troops)

    def _reserve_breach(self, intent):
        """How far below the reserve line (RESERVE of max troops) an
        attack/boat intent takes the army, counting only what this attack
        takes below it, as a fraction of the reserve (0 to 1). 0 for
        anything else, or when the amount is left to the engine (None)."""
        if not intent or intent.get("type") not in _SEND_ACTIONS:
            return 0.0
        sent, agent = intent.get("troops"), self.game.agent
        if sent is None or agent is None:
            return 0.0
        line = RESERVE * float(agent.maxTroops or 0.0)  # cap from the engine
        if line <= 0:
            return 0.0
        troops = float(agent.troops)
        after = troops - min(float(sent), troops)
        below_before = max(0.0, line - troops)
        below_after = max(0.0, line - after)
        return min((below_after - below_before) / line, 1.0)

    def board_summary(self):
        """Log lines describing the board at the end of the game (see
        board_stats.py). Display only."""
        return self.board.summary(self.game.tick, self.prev["gold"])

    def is_largest(self):
        """Whether the agent owns the most tiles of any player (ties count)."""
        players = self.game.tick.players
        mine = next((p.numTilesOwned for p in players if p.smallID == self.viewer), 0)
        others = [p.numTilesOwned for p in players if p.smallID != self.viewer]
        return mine > 0 and mine >= max(others, default=0)

    def progress_to_win(self):
        """How close the agent got to winning, 0 to 1: its share of the
        land / WIN_SHARE. Being the largest doesn't count as 1: measured, it
        allied the last nations once it led and sat out the step cap, which
        kept the whole survival bonus. Now a stalemate at 55% keeps 69%, so
        the rest has to be taken, by letting alliances run out and attacking."""
        players = self.game.tick.players
        mine = next((p.numTilesOwned for p in players if p.smallID == self.viewer), 0)
        return min(1.0, mine / max(self.land_tiles, 1) / WIN_SHARE)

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

    def _reward(self, done, won, truncated=False):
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

        def logchange(a, b):
            """log(a / b), capped at +/-LOG_CAP; 0 from nothing, -LOG_CAP to
            nothing. Unlike rel(), a drop and the regrowth back cancel out
            (halve then double: -0.69 + 0.69), so the terms over a game add
            up to log(end / start). With rel() (-0.5 + 1.0) and the army
            counting only growth, draining the army by attacking and letting
            it regrow paid every time: measured, a game that clung on at 426
            tiles scored more than any win."""
            if b <= 0:
                return 0.0
            if a <= 0:
                return -LOG_CAP
            return max(-LOG_CAP, min(LOG_CAP, math.log(a / b)))

        terms = {
            "tiles": logchange(now["tiles"], prev["tiles"]),
            # Uncapped, unlike tiles and army: a cap would break the
            # telescoping (spend capped at -LOG_CAP, regrow over many
            # uncapped steps), and GOLD_FLOOR already bounds each step.
            "gold": math.log((GOLD_FLOOR + now["gold"]) / (GOLD_FLOOR + prev["gold"])),
            "allies": float(max(0, now["allies"] - prev["allies"])),
            "army": logchange(now["troops"], prev["troops"]),
            "enemy_damage": max(0.0, -rel(now["enemy_tiles"], prev["enemy_tiles"])),
            "kills": float(max(0, prev["enemies_alive"] - now["enemies_alive"])),
        }
        weights = PHASE_WEIGHTS[self.phase]
        reward = sum(weights[k] * v for k, v in terms.items())

        # Punish long stretches of doing nothing. Starts once the streak
        # passes IDLE_LIMIT and grows with each extra noop (capped).
        if self.idle_streak > IDLE_LIMIT:
            extra = min(self.idle_streak - IDLE_LIMIT, IDLE_COST_CAP)
            reward -= self._charge("idle", IDLE_COST * extra, IDLE_COST_GAME_CAP)

        # Attacking from below the troop reserve.
        terms["reserve_breach"] = self.reserve_breach
        self.reserve_charged = self._charge("reserve", RESERVE_COST * self.reserve_breach,
                                            RESERVE_COST_CAP)
        reward -= self.reserve_charged

        # Diplomacy: betrayal, and alliances with tribes.
        ev = self.events
        terms.update({k: float(v) for k, v in ev.items()})
        reward -= BREAK_ALLIANCE_COST * ev["alliances_broken"]
        reward -= TRIBE_ALLIANCE_COST * ev["tribe_alliance_asks"]

        # Attacks: fewer, bigger ones, no poking nations, finish them off.
        reward -= self._charge("attacks", ATTACK_COST * ev["attacks_sent"], ATTACK_COST_CAP)
        reward -= self._charge("provocation", PROVOKE_COST * ev["provocation"],
                               PROVOKE_COST_CAP)
        reward += NATION_KILL_BONUS * ev["nations_killed"]

        # Buildings: cities first (defense posts are masked, see
        # defense_posts_allowed).
        for _ in range(ev["cities_built"]):
            if self.cities_built < CHEAP_CITIES:
                reward += CITY_BONUS_FIRST
            elif self.cities_built < BONUS_CITIES:
                reward += CITY_BONUS_LATER
            self.cities_built += 1

        # Staying alive (ended games get the terminal reward instead).
        alive = self.game.agent is not None and not done
        terms["alive"] = float(alive)
        if alive:
            reward += SURVIVAL_BONUS
            self.survival_paid += SURVIVAL_BONUS

        # Terminal rewards, same in every phase (see WIN_BONUS for the order).
        if done and won:
            steps_left = 0 if self.max_steps is None else max(0, self.max_steps - self.steps)
            reward += WIN_BONUS + SURVIVAL_BONUS * steps_left
        elif done:
            reward -= LOSS_PENALTY + self.survival_paid
        elif truncated:
            reward -= self.survival_paid * (1.0 - self.progress_to_win())

        self.prev = now
        return reward, terms

    def _charge(self, name, cost, cap):
        """``cost``, cut to what's left of this game's ``cap`` for ``name``."""
        paid = self.costs_paid.get(name, 0.0)
        cost = max(0.0, min(cost, cap - paid))
        self.costs_paid[name] = paid + cost
        return cost

    def close(self):
        self.game.close()