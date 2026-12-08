"""Minimal REINFORCE: play one game with the policy, then update it.

For each step it samples every head (action type, unit, tile cell, target
player, amount) from the masked policy, sends the intent through the
Gymnasium env, and records the choices. After the episode it re-runs the
policy on the recorded inputs, computes the log-probability of each choice,
and nudges the network toward choices that led to higher return.

Run from the project root:
    python rl_train.py
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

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
    EncodedAction,
    decode_amount_bucket,
    encode_tile_target_mask,
)
from openfront_il.features.observation_encoder import decode_tile_state
from openfront_il.models.checkpoint_format import load_checkpoint, save_checkpoint
from openfront_rl.env import OpenFrontEnv


CHECKPOINT_DIR = DEFAULT_CHECKPOINT.parent
BC_PATH = CHECKPOINT_DIR / "bc.pt"          # original weights from IL side
LATEST_PATH = CHECKPOINT_DIR / "latest.pt"  # the most up to date version of the model
BEST_PATH = CHECKPOINT_DIR / "best.pt"      # best weights so far (averaged over 10 games)
WINDOW = 10


EPISODES = 100000000
STEPS_PER_EPISODE = 2000
LEARNING_RATE = 1e-5         # small since were fine tuning a policy already made, (don't want to wreck what we already have)
GAMMA = 0.99
NOOP_PENALTY = 0.0
MAP, BOTS = "Onion", 4

NOOP = ACTION_TYPES.index("noop")
_OWNER_MASK = 0xFFF


@dataclass
class StepRecord:
    """Everything needed to recompute this step's log-probability."""
    inputs: ModelInputs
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

def _masked(logits: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    legal = torch.from_numpy(np.asarray(mask, dtype=bool))
    return logits.masked_fill(~legal, torch.finfo(logits.dtype).min)


def sample(logits: torch.Tensor, mask: np.ndarray) -> int:
    return int(torch.distributions.Categorical(logits=_masked(logits, mask)).sample())


def log_prob(logits: torch.Tensor, mask: np.ndarray, index: int) -> torch.Tensor:
    return torch.log_softmax(_masked(logits, mask), dim=-1)[index]


def forward(policy, inputs: ModelInputs, action_type: int | None = None):
    """One forward pass on a batch of one (same call PolicyAgent makes)."""
    return policy(
        torch.from_numpy(inputs.spatial).unsqueeze(0),
        torch.from_numpy(inputs.flat).unsqueeze(0),
        torch.from_numpy(inputs.player_features).unsqueeze(0),
        torch.ones(1, len(inputs.candidate_ids), dtype=torch.bool),
        action_type=None if action_type is None else torch.tensor([action_type]),
        candidate_cells=torch.from_numpy(inputs.candidate_cells).long().unsqueeze(0),
    )


def action_logits(out) -> torch.Tensor:
    logits = out["action_type"][0].clone()
    logits[NOOP] -= NOOP_PENALTY
    return logits


# ---------------------------------------------------------------- rollout step

def act_and_record(agent: PolicyAgent, tick):
    """Samples one decision. Returns (StepRecord | None, intent | None)."""
    policy, decoder, header = agent.policy, agent._decoder, agent._header
    me = next(p for p in tick.players if p.clientID == AGENT_CLIENT_ID)
    legality = tick.legal[AGENT_CLIENT_ID]
    inputs = agent.build_inputs(tick, me.smallID)

    boats = sum(1 for u in tick.units if u.ownerSmallID == me.smallID and u.type == "Transport")
    action_mask = agent.action_type_mask(inputs, legality, me, tick.spawnPhase, boats)
    if not action_mask.any():
        return None, None

    with torch.no_grad():
        first = forward(policy, inputs)
        action = sample(action_logits(first), action_mask)
        record = StepRecord(inputs=inputs, action=action, action_mask=action_mask)
        if action == NOOP:
            return record, None
        out = forward(policy, inputs, action)  # heads conditioned on the chosen action

    name = ACTION_TYPES[action]
    factor = agent.cell_factor

    unit_index = 0
    if name == "build_unit":
        unit_mask = buildable_unit_mask(decoder, legality, inputs.spatial)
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

def step_log_prob(policy, rec: StepRecord) -> torch.Tensor:
    """Log-probability of everything sampled on this step (with gradients)."""
    out = forward(policy, rec.inputs, rec.action)
    lp = log_prob(action_logits(out), rec.action_mask, rec.action)
    if rec.unit is not None:
        lp = lp + log_prob(out["unit_type"][0], rec.unit_mask, rec.unit)
    if rec.cell is not None:
        lp = lp + log_prob(out["tile_target"][0].reshape(-1), rec.cell_mask, rec.cell)
    if rec.player is not None:
        lp = lp + log_prob(out["target_player"][0], rec.player_mask, rec.player)
    if rec.bucket is not None:
        lp = lp + torch.log_softmax(out["amount"][0], dim=-1)[rec.bucket]
    return lp


def discounted_returns(rewards: list[float]) -> torch.Tensor:
    returns, running = [], 0.0
    for reward in reversed(rewards):
        running = reward + GAMMA * running
        returns.append(running)
    return torch.tensor(returns[::-1], dtype=torch.float32)


def update(policy, optimizer, records: list[StepRecord]) -> None:
    returns = discounted_returns([r.reward for r in records])
    advantages = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)

    optimizer.zero_grad()
    for rec, advantage in zip(records, advantages):
        loss = -(advantage * step_log_prob(policy, rec)) / len(records)
        loss.backward()  # one step at a time so memory doesn't pile up
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()


# ---------------------------------------------------------------- main

def run_episode(env: OpenFrontEnv, agent: PolicyAgent, seed: int):
    env.reset(seed=seed)
    agent.reset(env.game.header)
    records: list[StepRecord] = []
    counts: Counter[str] = Counter()
    for _ in range(STEPS_PER_EPISODE):
        record, intent = act_and_record(agent, env.game.tick)
        _, reward, done, _, info = env.step(intent)
        counts[ACTION_TYPES[record.action] if record and intent else "noop/none"] += 1
        if record is not None:
            record.reward = reward
            records.append(record)
        elif records:
            records[-1].reward += reward  # no decision this step: credit the last one
        if done:
            print("episode ended:", "won" if info["won"] else "agent eliminated")
            break
    return records, counts

def save_atomic(path, policy, metadata):
    temp = path.with_name(path.name + ".tmp")
    save_checkpoint(temp, policy, metadata)
    temp.replace(path)

def main():
    start_path = LATEST_PATH if LATEST_PATH.exists() else BC_PATH
    if not start_path.exists():
        print(f"Missing {start_path}")
        return

    env = OpenFrontEnv(map=MAP, bots=BOTS, ticks_per_step=10)
    try:
        policy, metadata = load_checkpoint(start_path)
        agent = PolicyAgent(policy)
        optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)

        cfg = metadata.training_config
        start = int(cfg.get("rl_episodes", 0))
        best_score = float(cfg.get("rl_best_score", float("-inf")))
        recent = deque(cfg.get("rl_recent_rewards", []), maxlen=WINDOW)
        print(f"loaded {start_path.name}, starting at RL game {start}")

        for episode in range(start, start + EPISODES):
            records, counts = run_episode(env, agent, seed=episode)
            total = sum(r.reward for r in records)
            print(
                f"episode {episode}: {len(records)} decisions | total reward {total:+.3f} "
                f"| tiles {env.prev_tiles} | gold {env.prev_gold:.0f}"
            )
            print("  intents sent:", dict(counts))
            if records:
                update(policy, optimizer, records)

            recent.append(total)
            improved = False
            if len(recent) == WINDOW:
                score = sum(recent) / WINDOW
                if score > best_score:
                    best_score, improved = score, True
                    cfg["rl_best_score"] = score
            cfg["rl_episodes"] = episode + 1
            cfg["rl_recent_rewards"] = list(recent)

            save_atomic(LATEST_PATH, policy, metadata)
            print("  saved latest.pt")
            if improved:
                save_atomic(BEST_PATH, policy, metadata)
                print(f"  new best (avg of last {WINDOW} = {best_score:+.3f}) -> best.pt")
    finally:
        env.close()


if __name__ == "__main__":
    main()