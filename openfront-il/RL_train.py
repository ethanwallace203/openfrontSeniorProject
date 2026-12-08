"""PPO with a value head: play several games with the policy at once, then update it.

For each step it samples every head (action type, unit, tile cell, target
player, amount) from the masked policy, sends the intent through the
Gymnasium env, and records the choices. After a round of games it scores
each step with GAE (from a value head that predicts the return from each
state) and runs a few clipped PPO passes over the round's steps, nudging
the network toward choices that did better than the value head expected.
The value head is saved beside each policy checkpoint (latest_value.pt).

Speed: NUM_GAMES worker processes each play one game per round, each with
its own game engine and its own copy of the policy (forward passes on
ROLLOUT_DEVICE). Every round's games feed one update(), batched on DEVICE.
Each round's output ends with a timing breakdown and games/hour.

Run from the project root:
    python RL_train.py
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from openfront_il.agent.live_game import AGENT_CLIENT_ID
from openfront_il.agent.play import (
    DEFAULT_CHECKPOINT,
    ModelInputs,
    PolicyAgent,
    boat_tile_mask,
    buildable_unit_mask,
    player_target_mask,
)
from openfront_il.features.action_encoder import (
    ACTION_TYPES,
    AMOUNT_ACTION_TYPES,
    PLAYER_TARGET_ACTION_TYPES,
    TILE_TARGET_ACTION_TYPES,
    UNIT_TYPES,
    EncodedAction,
    decode_amount_bucket,
    encode_tile_target_mask,
)
from openfront_il.features.observation_encoder import (
    SPATIAL_CHANNELS,
    decode_tile_state,
    spatial_channel,
)
from openfront_il.models.checkpoint_format import load_checkpoint, save_checkpoint
from openfront_rl.env import RESERVE, OpenFrontEnv, defense_posts_allowed


CHECKPOINT_DIR = DEFAULT_CHECKPOINT.parent
BC_PATH = CHECKPOINT_DIR / "bc.pt"          # original weights from IL side
LATEST_PATH = CHECKPOINT_DIR / "latest.pt"  # the most up to date version of the model
BEST_PATH = CHECKPOINT_DIR / "best.pt"      # best weights so far (averaged over 10 games)
WINDOW = 10


EPISODES = 100000000
STEPS_PER_EPISODE = 2000
# Small since we're fine-tuning a policy already made (don't want to wreck
# what we already have). Measured per PPO round: 1e-5 and 5e-5 moved the
# policy too little to measure (KL ~0.0001, nothing clipped); 2e-4 gave KL
# 0.0006-0.0033 with 0.4-3.8% clipped, well under the TARGET_KL stop.
# Healthy is roughly KL 0.005-0.02 with a few % clipped: raise it if KL stays
# well under that, lower it if rounds keep stopping early.
# 1e-4 from curriculum level 3: at 2e-4 clipping reached 10-14% and the
# success rate slid from 21 to 11 of 40 over ~30 games.
LEARNING_RATE = 1e-4
GAMMA = 0.99
# Subtracted from the noop logit when sampling and in the update (so the
# gradients stay exact for the policy that actually played). The starting
# imitation model gave noop ~0.999 in live games: log-odds ln(999) ~ 6.9.
# Humans in held-out games idled ~62-70% of steps: ln(0.7 / 0.3) ~ 0.85.
# 6.9 - 0.85 ~ 6 should have given roughly a human idle rate, but measured
# in live games 6 overshot (noop on only 1-30% of steps, constant attacks,
# troops donated away): once the agent acts, its states stop looking like
# the "stuck at spawn" ones that estimate came from. 3.5 is the next try.
# Lower it as RL learns to act on its own.
NOOP_PENALTY = 3.5
# 10 tribes (was 4): more to take early and more chances at kills. With 4
# the nations ate every tribe before the agent got one.
MAP, BOTS = "Onion", 10

# Opponent strength, as a curriculum of (difficulty, nations) levels. On
# Medium with Onion's own 3 nations the imitation model lost 80 games of 80,
# which leaves PPO nothing to contrast: no win ever happens, so the win bonus
# never teaches anything. So start where it can succeed sometimes and move up
# a level automatically once it succeeds (EpisodeResult.succeeded: a win, or
# the step cap as the largest player) in PROMOTE_WIN_RATE of the last
# PROMOTE_WINDOW games at the current one. Difficulty is Easy / Medium /
# Hard / Impossible; nations is a count, "default" (the map's own: 3 on
# Onion) or "disabled". The level is saved in the checkpoint, so a restart
# resumes it.
# Measured with the imitation model: even one Easy nation snowballs on Onion
# (with the agent idle it killed all 4 bots, 79k tiles, by step 366; the
# imitation model lost 4 of 4), while against bots alone it lost 2 of 4,
# idled to the step cap once and held 64% of the map at the cap once.
CURRICULUM: list[tuple[str, int | str]] = [
    ("Easy", "disabled"),
    ("Easy", 1),
    ("Easy", "default"),
    # Medium with one nation before all three: against three Medium nations
    # it succeeded in 2 of 34, every loss the same early collapse (peak by
    # step ~400, eliminated by ~800), so the losses taught it little.
    ("Medium", 1),
    ("Medium", "default"),
    ("Hard", "default"),
]
PROMOTE_WIN_RATE = 0.6
# Bump when env.py's reward changes, so best.pt's score starts over.
# 3: diplomacy and building terms. 4: decisive attacks (attack, provoke and
# nation-kill terms, no idle cost while building up), defense posts by land,
# reserve cost 1.5, proportional step cap. 5: provocation only for starting
# a war, attack/provocation costs capped per game. 6: defense posts masked
# past the allowance instead of charged. 7: city bonus for the first 10
# only, attacks on tribes free, 10 tribes, no alliances with tribes
# (masked). 8: one telescoping gold term (no spend/regrow farm), full army
# counts as idle without an attack, idle cost capped per game. 9: at a full
# army only attacks of 25%+ of its troops count as acting, step cap pays by
# share of the map / 80%, nukes masked off targets that would hit its own
# or an ally's land. 10: free waiting while building up only in phase 3,
# reserve cost capped per game (troop donations masked).
REWARD_VERSION = 10
# Games against stronger nations take longer to decide: 2000 steps (~33
# minutes of game time) would cut more good games off at the cap, which
# then judges them on land alone. Difficulties not listed use
# STEPS_PER_EPISODE.
STEPS_BY_DIFFICULTY = {"Medium": 3000, "Hard": 3000}
PROMOTE_WINDOW = 40

# PPO. Each round's steps are reused for up to PPO_EPOCHS passes, in
# minibatches of PPO_MINIBATCH steps (each processed UPDATE_BATCH at a time),
# with the policy's step size held in check by clipping the probability
# ratio to 1 +/- CLIP_RANGE and stopping a round early once it has moved
# TARGET_KL away from the policy that played.
GAE_LAMBDA = 0.95
PPO_EPOCHS = 4
PPO_MINIBATCH = 256
CLIP_RANGE = 0.2
TARGET_KL = 0.02
# Bonus on the action-type head's entropy, so the policy can't collapse
# onto one choice (e.g. always noop) and stop exploring. 0.005 since
# entropy crept from 0.79 to 1.06 at level 3 (more random, not better).
ENTROPY_COEF = 0.005
VALUE_COEF = 0.5
# The value head starts untrained (bc.pt has none), so it learns much faster
# than the policy, which is being fine-tuned.
VALUE_LEARNING_RATE = 1e-3
MAX_GRAD_NORM = 1.0
TICKS_PER_STEP = 10

# Games played at once, one worker process (and one game engine) each. Every
# round's games feed a single update. Each game needs roughly one core for
# its engine plus THREADS_PER_GAME for its forward passes and encoding.
# 2 on the DGX Spark: with Ollama's ~68 GB resident, 3-4 games plus the
# update ran it out of memory.
NUM_GAMES = 2
# Torch CPU threads per game worker. Left at the default, every worker would
# use every core and they'd fight over them.
THREADS_PER_GAME = 3

# Where update() runs, and where each worker's forward passes run.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROLLOUT_DEVICE = DEVICE

# Recorded steps per forward/backward pass in update(). Any value gives the
# same gradient as one step at a time. On CPU at Onion size (512x512): 1-8
# all ~65 ms per step, 32 ~95 ms (activations stop fitting in cache), so 8
# there; on a GPU, bigger batches are what make the update fast.
# 8 on the GPU too: on the Spark's shared memory, 32 spiked by 8+ GB during
# the update (measured: 11.6 GB free -> under 4 GB) and was also slower
# per step (~54 ms vs ~48 ms).
UPDATE_BATCH = 8

NOOP = ACTION_TYPES.index("noop")
_OWNER_MASK = 0xFFF

# Seconds spent in each phase this episode (cleared by run_episode): the game
# engine, encoding the map, the policy's forward passes, and the
# masks/sampling around them ("act" is the whole decision).
TIMES: Counter[str] = Counter()


@contextmanager
def timed(phase: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        TIMES[phase] += time.perf_counter() - start


@dataclass
class StoredInputs:
    """A step's ModelInputs as kept until update(). The spatial tensor is
    bit-packed over channels (every channel is 0/1): 4 bytes per tile instead
    of 25, ~1MB instead of ~6.5MB per step on Onion — a 2000-step episode
    otherwise holds ~13GB of spatials in RAM."""
    spatial_bits: np.ndarray      # [ceil(C / 8), H, W] uint8
    flat: np.ndarray              # [F] float32
    player_features: np.ndarray   # [N, P] float32
    candidate_cells: np.ndarray   # [H', W'] int16

    @classmethod
    def pack(cls, inputs: ModelInputs) -> StoredInputs:
        # Same bytes as np.packbits(spatial, axis=0, bitorder="little"), but
        # one contiguous pass per channel: packbits along the channel axis
        # strides across memory and was measured at ~18 ms per step on Onion.
        # Relies on every channel being exactly 0/1 (encode_spatial's contract).
        spatial = inputs.spatial
        bits = np.zeros(((spatial.shape[0] + 7) // 8, *spatial.shape[1:]), dtype=np.uint8)
        for channel in range(spatial.shape[0]):
            bits[channel >> 3] |= spatial[channel] << (channel & 7)
        return cls(
            spatial_bits=bits,
            flat=inputs.flat,
            player_features=inputs.player_features,
            candidate_cells=inputs.candidate_cells,
        )

    def spatial(self) -> np.ndarray:
        """The original [C, H, W] uint8 spatial tensor."""
        return np.unpackbits(
            self.spatial_bits, axis=0, count=len(SPATIAL_CHANNELS), bitorder="little"
        )


@dataclass
class StepRecord:
    """Everything needed to recompute this step's log-probability."""
    inputs: StoredInputs
    action: int
    action_mask: np.ndarray
    reward: float = 0.0
    unit: int | None = None
    unit_mask: np.ndarray | None = None
    cell: int | None = None
    cell_mask: np.ndarray | None = None
    player: int | None = None
    player_mask: np.ndarray | None = None
    bucket: int | None = None


# ---------------------------------------------------------------- torch helpers

def _device_of(policy) -> torch.device:
    return next(policy.parameters()).device


def _masked(logits: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    legal = torch.from_numpy(np.asarray(mask, dtype=bool)).to(logits.device)
    return logits.masked_fill(~legal, torch.finfo(logits.dtype).min)


def sample(logits: torch.Tensor, mask: np.ndarray) -> int:
    return int(torch.distributions.Categorical(logits=_masked(logits, mask)).sample())


def chosen_log_probs(logits: torch.Tensor, mask: np.ndarray, index: torch.Tensor) -> torch.Tensor:
    """Row-wise: log-probability of ``index[i]`` under ``logits[i]`` masked
    by ``mask[i]``. ``[R, K]`` logits/mask, ``[R]`` index -> ``[R]``."""
    log_probs = torch.log_softmax(_masked(logits, mask), dim=-1)
    return log_probs.gather(1, index[:, None])[:, 0]


def forward(policy, inputs: ModelInputs, action_type: int | None = None):
    """One forward pass on a batch of one, on the policy's device."""
    device = _device_of(policy)
    return policy(
        torch.from_numpy(inputs.spatial).unsqueeze(0).to(device),
        torch.from_numpy(inputs.flat).unsqueeze(0).to(device),
        torch.from_numpy(inputs.player_features).unsqueeze(0).to(device),
        torch.ones(1, len(inputs.candidate_ids), dtype=torch.bool, device=device),
        action_type=None if action_type is None else torch.tensor([action_type], device=device),
        candidate_cells=torch.from_numpy(inputs.candidate_cells).long().unsqueeze(0).to(device),
    )


def action_logits(out) -> torch.Tensor:
    logits = out["action_type"][0].clone()
    logits[NOOP] -= NOOP_PENALTY
    return logits


# ---------------------------------------------------------------- rollout step

DEFENSE_POST = UNIT_TYPES.index("Defense Post")


def limit_defense_posts(unit_mask: np.ndarray, tick, me, land_tiles: int | None) -> np.ndarray:
    """``unit_mask`` with Defense Post taken out once the agent owns its
    allowance (env.defense_posts_allowed; posts under construction count).
    Unchanged when ``land_tiles`` is unknown."""
    if not land_tiles or not unit_mask[DEFENSE_POST]:
        return unit_mask
    posts = sum(1 for u in tick.units
                if u.ownerSmallID == me.smallID and u.type == "Defense Post")
    if posts < defense_posts_allowed(me.numTilesOwned, land_tiles):
        return unit_mask
    limited = unit_mask.copy()
    limited[DEFENSE_POST] = False
    return limited


# Outer blast radius in tiles (Config.ts nukeMagnitudes). MIRV: one
# warhead's, around the target; its warheads land all over the target
# player's land, so this only keeps it off targets right on the border.
NUKE_BLAST_RADIUS = {"Atom Bomb": 30, "Hydrogen Bomb": 100, "MIRV": 18}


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


def no_friendly_fire(tile_mask: np.ndarray, spatial: np.ndarray, unit: str) -> np.ndarray:
    """``tile_mask`` without nuke targets whose blast would reach the
    agent's or an ally's land (an ally nuked breaks the alliance).
    Unchanged for anything that isn't a nuke. Measured: its nukes were
    landing on its own territory."""
    radius = NUKE_BLAST_RADIUS.get(unit)
    if radius is None:
        return tile_mask
    return tile_mask & ~near_friendly_land(spatial, radius)


BOAT = ACTION_TYPES.index("boat")


def no_boats_when_drained(action_mask: np.ndarray, me) -> np.ndarray:
    """``action_mask`` without boats while the army is below the reserve
    line (env.RESERVE of the engine's max troops). Measured at Medium with
    one nation: 246-347 boats in 671-940 decisions, the army averaging
    13-17% of max, and the nation walking over it. Unchanged when the
    engine's max isn't known."""
    max_troops = getattr(me, "maxTroops", None)
    if not max_troops or not action_mask[BOAT] or me.troops >= RESERVE * max_troops:
        return action_mask
    limited = action_mask.copy()
    limited[BOAT] = False
    return limited


DONATE_TROOPS = ACTION_TYPES.index("donate_troops")


def no_troop_donations(action_mask: np.ndarray) -> np.ndarray:
    """``action_mask`` without donate_troops: troops given away are troops
    thrown out (measured: up to 56 donations a game, while losing)."""
    if not action_mask[DONATE_TROOPS]:
        return action_mask
    limited = action_mask.copy()
    limited[DONATE_TROOPS] = False
    return limited


_ALLIANCE_ASKS = frozenset(
    ACTION_TYPES.index(name) for name in ("allianceRequest", "allianceExtension")
)


def no_tribe_alliances(player_mask: np.ndarray, action: int, candidate_ids, tick) -> np.ndarray:
    """``player_mask`` with tribes (bots) taken out for alliance requests and
    extensions: an alliance with a tribe only stops the agent taking its
    land. Unchanged for every other action."""
    if action not in _ALLIANCE_ASKS:
        return player_mask
    tribes = [p.smallID for p in tick.players if p.type == "BOT"]
    return player_mask & ~np.isin(candidate_ids, tribes)


def act_and_record(agent: PolicyAgent, tick, land_tiles: int | None = None):
    """Samples one decision. Returns (StepRecord | None, intent | None).
    ``land_tiles``: the map's land, for the defense-post limit."""
    policy, decoder, header = agent.policy, agent._decoder, agent._header
    me = next(p for p in tick.players if p.clientID == AGENT_CLIENT_ID)
    legality = tick.legal[AGENT_CLIENT_ID]
    with timed("encode"):
        inputs = agent.build_inputs(tick, me.smallID)

    boats = sum(1 for u in tick.units if u.ownerSmallID == me.smallID and u.type == "Transport")
    action_mask = agent.action_type_mask(inputs, legality, me, tick.spawnPhase, boats)
    action_mask = no_troop_donations(no_boats_when_drained(action_mask, me))
    if not action_mask.any():
        return None, None

    with torch.no_grad():
        with timed("forward"):
            first = forward(policy, inputs)
        action = sample(action_logits(first), action_mask)
        record = StepRecord(
            inputs=StoredInputs.pack(inputs), action=action, action_mask=action_mask
        )
        if action == NOOP:
            return record, None
        with timed("forward"):
            out = forward(policy, inputs, action)  # heads conditioned on the chosen action

    name = ACTION_TYPES[action]
    factor = agent.cell_factor

    unit_index = 0
    if name == "build_unit":
        unit_mask = buildable_unit_mask(decoder, legality, inputs.spatial)
        unit_mask = limit_defense_posts(unit_mask, tick, me, land_tiles)
        if not unit_mask.any():
            return record, None
        unit_index = sample(out["unit_type"][0], unit_mask)
        record.unit, record.unit_mask = unit_index, unit_mask

    tile = None
    if name in TILE_TARGET_ACTION_TYPES:
        if name == "boat":
            owner_id = decode_tile_state(header, tick) & _OWNER_MASK
            tile_mask = boat_tile_mask(inputs.spatial, owner_id)
        else:
            tile_mask = encode_tile_target_mask(inputs.spatial, action, unit_index)
            if name == "build_unit":
                tile_mask = no_friendly_fire(tile_mask, inputs.spatial, UNIT_TYPES[unit_index])
        tile_logits = out["tile_target"][0]
        coarse_h, coarse_w = tile_logits.shape
        blocks = tile_mask[: coarse_h * factor, : coarse_w * factor].reshape(
            coarse_h, factor, coarse_w, factor
        )
        cell_mask = blocks.any(axis=(1, 3)).ravel()
        if not cell_mask.any():
            return record, None
        cell = sample(tile_logits.reshape(-1), cell_mask)
        record.cell, record.cell_mask = cell, cell_mask
        cy, cx = divmod(cell, coarse_w)
        ys, xs = np.nonzero(blocks[cy, :, cx, :])
        center = (factor - 1) / 2
        nearest = int(np.argmin((ys - center) ** 2 + (xs - center) ** 2))
        tile = (cx * factor + int(xs[nearest]), cy * factor + int(ys[nearest]))

    target = None
    if name in PLAYER_TARGET_ACTION_TYPES:
        player_mask = player_target_mask(legality, inputs.candidate_ids, action)
        player_mask = no_tribe_alliances(player_mask, action, inputs.candidate_ids, tick)
        if not player_mask.any():
            return record, None
        index = sample(out["target_player"][0], player_mask)
        record.player, record.player_mask = index, player_mask
        target = int(inputs.candidate_ids[index])

    amount = None
    if name in AMOUNT_ACTION_TYPES:
        amount_logits = out["amount"][0]
        bucket = sample(amount_logits, np.ones(len(amount_logits), dtype=bool))
        record.bucket = bucket
        amount = decode_amount_bucket(
            action, bucket, viewer_troops=me.troops, viewer_gold=float(me.gold)
        )

    encoded = EncodedAction(
        action_type=action,
        unit_type=unit_index,
        target_x=tile[0] if tile else None,
        target_y=tile[1] if tile else None,
        target_player_small_id=target,
        amount=amount,
    )
    intent = decoder.decode_action(encoded, tick=tick, viewer_small_id=me.smallID)
    return record, intent


# ---------------------------------------------------------------- learning

class ValueHead(torch.nn.Module):
    """Predicts the discounted return from a state, reading the policy's
    ``hidden`` state summary (``PolicyNetwork(..., return_hidden=True)``).

    It reads ``hidden.detach()``: the value loss trains only this head, never
    the imitation-trained encoder the policy shares — so large or badly
    scaled returns early in RL can't damage the policy's features."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden.detach()).squeeze(-1)


def value_path(policy_path: Path) -> Path:
    """Where the value head is saved next to a policy checkpoint
    (latest.pt -> latest_value.pt). Policy checkpoints keep their format."""
    return policy_path.with_name(policy_path.stem + "_value.pt")


def batch_log_probs(policy, records: list[StepRecord]) -> torch.Tensor:
    """``evaluate``'s log-probabilities alone."""
    return evaluate(policy, records)[0]


def evaluate(
    policy, records: list[StepRecord], value_head: ValueHead | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """From one forward pass over ``records`` on the policy's device:
    ``(log_probs, action_entropy, values)``, each ``[B]`` with gradients.

    - ``log_probs``: everything sampled on each step (action, unit, tile,
      player, amount), under the same masks and noop penalty as sampling.
    - ``action_entropy``: entropy of the masked action-type distribution.
    - ``values``: ``value_head``'s predicted return, or None without one.

    Every record must have the same map size (one episode, or one map).
    Candidate counts differ (players die), so player features are padded to
    the largest count and marked invalid; the policy gives invalid slots the
    minimum logit and their player masks are False, so they carry no
    probability — the same result as running each step on its own."""
    device = _device_of(policy)
    count = len(records)
    max_candidates = max(r.inputs.player_features.shape[0] for r in records)
    feature_dim = records[0].inputs.player_features.shape[1]
    features = np.zeros((count, max_candidates, feature_dim), dtype=np.float32)
    valid = np.zeros((count, max_candidates), dtype=bool)
    for i, rec in enumerate(records):
        n = rec.inputs.player_features.shape[0]
        features[i, :n] = rec.inputs.player_features
        valid[i, :n] = True

    actions = torch.tensor([r.action for r in records], device=device)
    out = policy(
        torch.from_numpy(np.stack([r.inputs.spatial() for r in records])).to(device),
        torch.from_numpy(np.stack([r.inputs.flat for r in records])).to(device),
        torch.from_numpy(features).to(device),
        torch.from_numpy(valid).to(device),
        action_type=actions,
        candidate_cells=torch.from_numpy(
            np.stack([r.inputs.candidate_cells for r in records])
        ).long().to(device),
        return_hidden=value_head is not None,
    )

    logits = out["action_type"].clone()
    logits[:, NOOP] -= NOOP_PENALTY
    action_masks = np.stack([r.action_mask for r in records])
    lp = chosen_log_probs(logits, action_masks, actions)

    legal = torch.from_numpy(action_masks).to(device)
    action_log_probs = torch.log_softmax(_masked(logits, action_masks), dim=-1)
    entropy = -torch.where(legal, action_log_probs.exp() * action_log_probs, 0.0).sum(-1)
    values = value_head(out["hidden"]) if value_head is not None else None

    def add(lp: torch.Tensor, head_logits: torch.Tensor, field: str, mask_of) -> torch.Tensor:
        """Adds the head's log-probability on the rows that sampled it."""
        rows = [i for i, r in enumerate(records) if getattr(r, field) is not None]
        if not rows:
            return lp
        index = torch.tensor(rows, device=device)
        chosen = torch.tensor([getattr(records[i], field) for i in rows], device=device)
        masks = np.stack([mask_of(records[i]) for i in rows])
        return lp.index_add(0, index, chosen_log_probs(head_logits[index], masks, chosen))

    def padded_player_mask(rec: StepRecord) -> np.ndarray:
        mask = np.zeros(max_candidates, dtype=bool)
        mask[: len(rec.player_mask)] = rec.player_mask
        return mask

    amount_count = out["amount"].shape[1]
    lp = add(lp, out["unit_type"], "unit", lambda r: r.unit_mask)
    lp = add(lp, out["tile_target"].reshape(count, -1), "cell", lambda r: r.cell_mask)
    lp = add(lp, out["target_player"], "player", padded_player_mask)
    lp = add(lp, out["amount"], "bucket", lambda r: np.ones(amount_count, dtype=bool))
    return lp, entropy, values


def gae(rewards: torch.Tensor, values: torch.Tensor, ended: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation over one game: ``(advantages,
    value_targets)``, each ``[T]``.

    ``ended``: the game finished (won or lost), so nothing follows its last
    step. Otherwise it hit the step cap mid-game, and the rest of the game is
    estimated from the value of its last recorded state (the state after the
    final step isn't recorded)."""
    steps = len(rewards)
    advantages = torch.zeros_like(rewards)
    after_end = rewards.new_zeros(()) if ended else values[-1]
    running = rewards.new_zeros(())
    for t in reversed(range(steps)):
        next_value = values[t + 1] if t + 1 < steps else after_end
        delta = rewards[t] + GAMMA * next_value - values[t]
        running = delta + GAMMA * GAE_LAMBDA * running
        advantages[t] = running
    return advantages, advantages + values


@dataclass
class UpdateStats:
    """Averages over every step the PPO update processed."""
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float      # how far the policy moved from the one that played
    clip_fraction: float  # share of steps whose probability ratio hit the clip
    epochs: int           # passes run (fewer than PPO_EPOCHS if TARGET_KL stopped it)

    def __str__(self) -> str:
        return (
            f"epochs {self.epochs} | policy loss {self.policy_loss:+.4f} | value loss "
            f"{self.value_loss:.4f} | entropy {self.entropy:.3f} | kl {self.approx_kl:.4f} "
            f"| clipped {self.clip_fraction:.1%}"
        )


def _chunks(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def ppo_update(
    policy,
    value_head: ValueHead,
    optimizer: torch.optim.Optimizer,
    episodes: Sequence[Sequence[StepRecord]],
    ended: Sequence[bool],
    rng: np.random.Generator | None = None,
) -> UpdateStats | None:
    """PPO on one round of games. ``ended[i]``: game ``i`` finished (won or
    lost) rather than hitting the step cap. None if no game recorded a step.

    1. With the weights that played (no gradients): each step's
       log-probability under the playing policy and its predicted value,
       then GAE advantages, normalized over the whole round.
    2. Up to PPO_EPOCHS shuffled passes in PPO_MINIBATCH-step minibatches
       (each one optimizer step, processed UPDATE_BATCH steps at a time):
       clipped policy loss, Huber value loss (robust to reward spikes), and
       an action-type entropy bonus. Stops early once a minibatch measures
       the policy more than 1.5 * TARGET_KL from the one that played.

    Minibatches only mix steps whose maps are the same size."""
    rng = rng if rng is not None else np.random.default_rng()
    games = [(episode, done) for episode, done in zip(episodes, ended) if episode]
    if not games:
        return None
    device = _device_of(policy)

    steps: list[StepRecord] = []
    old_log_probs, advantages, value_targets = [], [], []
    with torch.no_grad():
        for episode, done in games:
            log_probs, values = [], []
            for chunk in _chunks(episode, UPDATE_BATCH):
                chunk_log_probs, _, chunk_values = evaluate(policy, list(chunk), value_head)
                log_probs.append(chunk_log_probs)
                values.append(chunk_values)
            rewards = torch.tensor([r.reward for r in episode], dtype=torch.float32, device=device)
            game_advantages, game_targets = gae(rewards, torch.cat(values), done)
            steps.extend(episode)
            old_log_probs.append(torch.cat(log_probs))
            advantages.append(game_advantages)
            value_targets.append(game_targets)
    old_log_probs = torch.cat(old_log_probs)
    value_targets = torch.cat(value_targets)
    advantages = torch.cat(advantages)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    same_size: dict[tuple[int, ...], list[int]] = {}
    for index, record in enumerate(steps):
        same_size.setdefault(record.inputs.spatial_bits.shape, []).append(index)

    policy_params = list(policy.parameters())
    value_params = list(value_head.parameters())
    totals: Counter[str] = Counter()
    processed = 0
    epochs = 0
    stop = False
    for _ in range(PPO_EPOCHS):
        epochs += 1
        minibatches = [
            minibatch
            for indices in same_size.values()
            for minibatch in _chunks(rng.permutation(indices), PPO_MINIBATCH)
        ]
        for order in rng.permutation(len(minibatches)):
            minibatch = minibatches[order]
            optimizer.zero_grad()
            minibatch_kl = 0.0
            for chunk in _chunks(minibatch, UPDATE_BATCH):
                index = torch.as_tensor(np.asarray(chunk), device=device)
                log_probs, entropy, values = evaluate(policy, [steps[i] for i in chunk], value_head)
                log_ratio = log_probs - old_log_probs[index]
                ratio = log_ratio.exp()
                step_advantages = advantages[index]
                policy_loss = -torch.min(
                    ratio * step_advantages,
                    ratio.clamp(1 - CLIP_RANGE, 1 + CLIP_RANGE) * step_advantages,
                )
                value_loss = torch.nn.functional.smooth_l1_loss(
                    values, value_targets[index], reduction="none"
                )
                loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy
                (loss.sum() / len(minibatch)).backward()

                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).sum().item()
                    minibatch_kl += kl
                    totals["policy_loss"] += policy_loss.sum().item()
                    totals["value_loss"] += value_loss.sum().item()
                    totals["entropy"] += entropy.sum().item()
                    totals["approx_kl"] += kl
                    totals["clip_fraction"] += ((ratio - 1).abs() > CLIP_RANGE).sum().item()
            processed += len(minibatch)
            if minibatch_kl / len(minibatch) > 1.5 * TARGET_KL:
                # Measured before this minibatch's step: the policy has already
                # moved far enough from the one that played. Skip the step.
                stop = True
                break
            torch.nn.utils.clip_grad_norm_(policy_params, MAX_GRAD_NORM)
            torch.nn.utils.clip_grad_norm_(value_params, MAX_GRAD_NORM)
            optimizer.step()
        if stop:
            break

    count = max(processed, 1)
    return UpdateStats(
        policy_loss=totals["policy_loss"] / count,
        value_loss=totals["value_loss"] / count,
        entropy=totals["entropy"] / count,
        approx_kl=totals["approx_kl"] / count,
        clip_fraction=totals["clip_fraction"] / count,
        epochs=epochs,
    )


# ---------------------------------------------------------------- playing games

def run_episode(
    env: OpenFrontEnv,
    agent: PolicyAgent,
    seed: int,
    steps: int = STEPS_PER_EPISODE,
    stage: tuple[str, int | str] | None = None,
):
    """Plays one game, against ``stage``'s (difficulty, nations) if given.
    Returns (records, counts, won): ``won`` is None when the game hit
    ``steps`` before ending."""
    TIMES.clear()
    options = None if stage is None else {"difficulty": stage[0], "nations": stage[1]}
    env.max_steps = steps  # the step-cap and win rewards need it
    with timed("engine"):
        env.reset(seed=seed, options=options)
    agent.reset(env.game.header)
    records: list[StepRecord] = []
    counts: Counter[str] = Counter()
    won = None
    for _ in range(steps):
        with timed("act"):
            record, intent = act_and_record(agent, env.game.tick, env.land_tiles)
        with timed("engine"):
            _, reward, done, _, info = env.step(intent)
        counts[ACTION_TYPES[record.action] if record and intent else "noop/none"] += 1
        if record is not None:
            record.reward = reward
            records.append(record)
        elif records:
            records[-1].reward += reward  # no decision this step: credit the last one
        if done:
            won = bool(info["won"])
            break
    return records, counts, won


@dataclass
class GameConfig:
    """What every game worker needs to set itself up."""
    start_path: Path
    map: str
    bots: int
    ticks_per_step: int
    steps_per_episode: int
    threads: int
    device: str


@dataclass
class EpisodeResult:
    seed: int
    records: list[StepRecord]
    counts: Counter[str]
    won: bool | None        # None: hit the step cap before the game ended
    tiles: int
    gold: float
    times: dict[str, float] = field(default_factory=dict)
    largest: bool = False   # owned the most tiles of anyone when it ended
    board: list[str] = field(default_factory=list)  # log lines: env.board_summary()

    @property
    def succeeded(self) -> bool:
        """What the curriculum counts: a win, or reaching the step cap as the
        largest player. A strong game can run out of steps before anyone owns
        enough land to win (measured: 64% of Onion at the cap)."""
        return self.won is True or (self.won is None and self.largest)

    @property
    def steps(self) -> int:
        return sum(self.counts.values())

    @property
    def total_reward(self) -> float:
        return sum(r.reward for r in self.records)


@dataclass
class WorkerError:
    traceback: str


def steps_for(stage: tuple[str, int | str] | None, default: int) -> int:
    """The step cap for a game at ``stage`` (see STEPS_BY_DIFFICULTY)."""
    return default if stage is None else STEPS_BY_DIFFICULTY.get(stage[0], default)


def _is_largest(env: OpenFrontEnv) -> bool:
    """Whether the agent owns the most tiles of any player (ties count)."""
    return env.is_largest()


def _game_worker(config: GameConfig, tasks, results) -> None:
    """One worker process: its own game engine and its own copy of the
    policy. Each task is (weights, seed, stage): load the weights, play one
    game against the curriculum stage's opponents, send back its records.
    ``None`` ends the worker."""
    torch.set_num_threads(config.threads)
    env = None
    try:
        policy, _ = load_checkpoint(config.start_path)
        policy.to(config.device)
        agent = PolicyAgent(policy)
        # The agent encodes each tick itself (build_inputs), so the env doesn't.
        env = OpenFrontEnv(
            map=config.map,
            bots=config.bots,
            ticks_per_step=config.ticks_per_step,
            encode_observations=False,
        )
        while (task := tasks.get()) is not None:
            weights, seed, stage = task
            policy.load_state_dict(weights)
            records, counts, won = run_episode(
                env, agent, seed, steps_for(stage, config.steps_per_episode), stage
            )
            results.put(
                EpisodeResult(
                    seed=seed,
                    records=records,
                    counts=counts,
                    won=won,
                    tiles=int(env.prev["tiles"]),
                    gold=float(env.prev["gold"]),
                    times=dict(TIMES),
                    largest=_is_largest(env),
                    board=env.board_summary(),
                )
            )
    except Exception:
        results.put(WorkerError(traceback.format_exc()))
    finally:
        if env is not None:
            env.close()


class GamePool:
    """``count`` game worker processes. ``play`` hands each seed to a free
    worker and waits for every game to finish."""

    def __init__(self, config: GameConfig, count: int) -> None:
        # spawn, not fork: the parent holds CUDA state that can't be forked
        # (and spawn is the only option on Windows anyway).
        context = mp.get_context("spawn")
        self.tasks = context.Queue()
        self.results = context.Queue()
        self.workers = [
            context.Process(
                target=_game_worker, args=(config, self.tasks, self.results), daemon=True
            )
            for _ in range(count)
        ]
        for worker in self.workers:
            worker.start()

    def play(
        self,
        weights: dict[str, torch.Tensor],
        seeds: Sequence[int],
        stage: tuple[str, int | str] | None = None,
    ) -> list[EpisodeResult]:
        for seed in seeds:
            self.tasks.put((weights, seed, stage))
        results: list[EpisodeResult] = []
        while len(results) < len(seeds):
            try:
                item = self.results.get(timeout=30)
            except queue.Empty:
                dead = [w.exitcode for w in self.workers if not w.is_alive()]
                if dead:
                    raise RuntimeError(f"game worker(s) died with exit codes {dead}") from None
                continue
            if isinstance(item, WorkerError):
                raise RuntimeError("a game worker failed:\n" + item.traceback)
            results.append(item)
        return sorted(results, key=lambda r: r.seed)

    def close(self) -> None:
        for _ in self.workers:
            self.tasks.put(None)
        for worker in self.workers:
            worker.join(timeout=30)
            if worker.is_alive():
                worker.terminate()


def timing_report(results: Sequence[EpisodeResult], play_seconds: float, update_seconds: float) -> str:
    """Where a round's time went: per-step cost inside the games (summed over
    every game), then the round's wall time and games per hour."""
    times: Counter[str] = Counter()
    for result in results:
        times.update(result.times)
    steps = max(sum(result.steps for result in results), 1)
    phases = {
        "engine": times["engine"],
        "encode": times["encode"],
        "forward": times["forward"],
        "masks/other": times["act"] - times["encode"] - times["forward"],
    }
    lines = [f"    {name:<12}{seconds / steps * 1000:7.1f} ms/step" for name, seconds in phases.items()]
    round_seconds = max(play_seconds + update_seconds, 1e-9)
    lines.append(
        f"    round: playing {play_seconds:.1f}s ({len(results)} games in parallel)"
        f" + update {update_seconds:.1f}s ({update_seconds / steps * 1000:.1f} ms/step)"
        f" -> {len(results) / round_seconds * 3600:.0f} games/hour"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------- curriculum

@dataclass
class Curriculum:
    """Which CURRICULUM level the games are played at, and the record of
    successes (EpisodeResult.succeeded) at that level. Moves up a level once
    the last PROMOTE_WINDOW games there succeeded at PROMOTE_WIN_RATE or
    better; the record starts over at each new level."""
    level: int = 0
    results: list[bool] = field(default_factory=list)

    @property
    def stage(self) -> tuple[str, int | str]:
        return CURRICULUM[self.level]

    @property
    def is_last(self) -> bool:
        return self.level == len(CURRICULUM) - 1

    def record(self, wins: Sequence[bool]) -> bool:
        """Adds a round's results. Returns True if that earned a promotion."""
        self.results = (self.results + list(wins))[-PROMOTE_WINDOW:]
        ready = len(self.results) == PROMOTE_WINDOW
        if ready and not self.is_last and sum(self.results) / PROMOTE_WINDOW >= PROMOTE_WIN_RATE:
            self.level += 1
            self.results = []
            return True
        return False

    def describe(self) -> str:
        difficulty, nations = self.stage
        return (
            f"level {self.level + 1}/{len(CURRICULUM)} ({difficulty}, nations={nations}) | "
            f"succeeded in {sum(self.results)} of the last {len(self.results)} "
            f"(promote at {PROMOTE_WIN_RATE:.0%} of {PROMOTE_WINDOW})"
        )


# ---------------------------------------------------------------- main

def save_atomic(path, policy, metadata, value_head: ValueHead | None = None):
    """Saves the policy checkpoint (format unchanged) and, if given, the
    value head beside it (``value_path``), each written to a temp file first."""
    temp = path.with_name(path.name + ".tmp")
    save_checkpoint(temp, policy, metadata)
    temp.replace(path)
    if value_head is not None:
        target = value_path(path)
        temp = target.with_name(target.name + ".tmp")
        torch.save(value_head.state_dict(), temp)
        temp.replace(target)


def main():
    start_path = LATEST_PATH if LATEST_PATH.exists() else BC_PATH
    if not start_path.exists():
        print(f"Missing {start_path}")
        return

    policy, metadata = load_checkpoint(start_path)
    policy.to(DEVICE)
    value_head = ValueHead(policy.hidden_dim).to(DEVICE)
    if value_path(start_path).exists():
        value_head.load_state_dict(torch.load(value_path(start_path), map_location=DEVICE))
        print(f"loaded value head from {value_path(start_path).name}")
    else:
        print("no saved value head: starting one from scratch")
    optimizer = torch.optim.Adam(
        [
            {"params": policy.parameters(), "lr": LEARNING_RATE},
            {"params": value_head.parameters(), "lr": VALUE_LEARNING_RATE},
        ]
    )
    rng = np.random.default_rng()

    cfg = metadata.training_config
    start = int(cfg.get("rl_episodes", 0))
    # Scores from a different reward version aren't comparable (the troop
    # reserve and terminal rewards of version 2 score games differently),
    # so best.pt starts over then, as it does at a new curriculum level.
    if cfg.get("rl_reward_version") != REWARD_VERSION:
        cfg.pop("rl_best_score", None)
        cfg["rl_recent_rewards"] = []
        cfg["rl_reward_version"] = REWARD_VERSION
    best_score = float(cfg.get("rl_best_score", float("-inf")))
    recent = deque(cfg.get("rl_recent_rewards", []), maxlen=WINDOW)
    curriculum = Curriculum(
        level=min(int(cfg.get("rl_level", 0)), len(CURRICULUM) - 1),
        results=list(cfg.get("rl_level_results", [])),
    )
    print(
        f"loaded {start_path.name}, starting at RL game {start}: {NUM_GAMES} games at a time, "
        f"playing on {ROLLOUT_DEVICE}, updating on {DEVICE} (batch {UPDATE_BATCH})"
    )
    print(f"curriculum: {curriculum.describe()}")

    config = GameConfig(
        start_path=start_path,
        map=MAP,
        bots=BOTS,
        ticks_per_step=TICKS_PER_STEP,
        steps_per_episode=STEPS_PER_EPISODE,
        threads=THREADS_PER_GAME,
        device=ROLLOUT_DEVICE,
    )
    pool = GamePool(config, NUM_GAMES)
    try:
        for first in range(start, start + EPISODES, NUM_GAMES):
            weights = {name: value.detach().cpu() for name, value in policy.state_dict().items()}
            play_start = time.perf_counter()
            results = pool.play(weights, range(first, first + NUM_GAMES), curriculum.stage)
            play_seconds = time.perf_counter() - play_start

            for result in results:
                outcome = {True: "won", False: "lost", None: "step cap"}[result.won]
                if result.won is None and result.largest:
                    outcome += " (largest)"
                print(
                    f"episode {result.seed}: {outcome} | {len(result.records)} decisions "
                    f"| total reward {result.total_reward:+.3f} | tiles {result.tiles} "
                    f"| gold {result.gold:.0f}"
                )
                for line in result.board:
                    print(line)
                print("  intents sent:", dict(result.counts))

            update_start = time.perf_counter()
            stats = ppo_update(
                policy,
                value_head,
                optimizer,
                [result.records for result in results],
                [result.won is not None for result in results],
                rng,
            )
            update_seconds = time.perf_counter() - update_start
            if stats is not None:
                print(f"  ppo: {stats}")
            print("  time per phase:")
            print(timing_report(results, play_seconds, update_seconds))

            for result in results:
                recent.append(result.total_reward)
            improved = False
            if len(recent) == WINDOW:
                score = sum(recent) / WINDOW
                if score > best_score:
                    best_score, improved = score, True
                    cfg["rl_best_score"] = score
            cfg["rl_episodes"] = first + NUM_GAMES
            cfg["rl_recent_rewards"] = list(recent)

            passed_level = curriculum.level
            promoted = curriculum.record([result.succeeded for result in results])
            if promoted:
                # Rewards at the new level aren't comparable to the old one's
                # (harder opponents score less), so best.pt starts over there.
                best_score = float("-inf")
                recent.clear()
                cfg.pop("rl_best_score", None)
                cfg["rl_recent_rewards"] = []
            cfg["rl_level"] = curriculum.level
            cfg["rl_level_results"] = list(curriculum.results)
            print(f"  curriculum: {curriculum.describe()}")

            save_atomic(LATEST_PATH, policy, metadata, value_head)
            print("  saved latest.pt")
            if improved and not promoted:
                save_atomic(BEST_PATH, policy, metadata, value_head)
                print(f"  new best (avg of last {WINDOW} = {best_score:+.3f}) -> best.pt")
            if promoted:
                # Keep the model that passed each level: best.pt is about to
                # be overwritten by the next level's best.
                passed_path = CHECKPOINT_DIR / f"passed_level{passed_level + 1}.pt"
                save_atomic(passed_path, policy, metadata, value_head)
                print(
                    f"  PROMOTED: passed level {passed_level + 1}, now "
                    f"{curriculum.stage[0]} with nations={curriculum.stage[1]} "
                    f"(saved {passed_path.name})"
                )
    finally:
        pool.close()


if __name__ == "__main__":
    # Run as the importable module RL_train rather than as __main__, so what
    # the game workers send back (StepRecord, EpisodeResult) pickles under a
    # name both sides can import, and the workers' target can be found.
    import RL_train

    RL_train.main()
