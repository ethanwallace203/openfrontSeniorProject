"""``RL_train.py``'s packed step storage and batched update: packing must
round-trip the spatial tensor exactly, and batching must give the same
log-probabilities and the same update as running one step at a time."""

from __future__ import annotations

import copy
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from openfront_il.agent.play import ModelInputs
from openfront_il.features.action_encoder import (
    ACTION_TYPES,
    AMOUNT_BUCKET_VALUES,
    UNIT_TYPES,
)
from openfront_il.features.observation_encoder import (
    FLAT_FEATURES,
    PLAYER_FEATURES,
    SPATIAL_CHANNELS,
)
from openfront_il.training import bc_trainer
from openfront_il.training.config import ModelConfig

pytest.importorskip("gymnasium")

_RL_TRAIN = Path(__file__).resolve().parents[3] / "RL_train.py"
_spec = importlib.util.spec_from_file_location("RL_train", _RL_TRAIN)
assert _spec is not None and _spec.loader is not None
rl_train = importlib.util.module_from_spec(_spec)
sys.modules["RL_train"] = rl_train  # dataclasses look their module up here
_spec.loader.exec_module(rl_train)

SIZE = 16  # map side; the tiny policy's 2 conv layers make 4x4 cells


def _tiny_policy() -> torch.nn.Module:
    model_config = ModelConfig()
    model_config.spatial_encoder.conv_channels = [4, 8]
    model_config.spatial_encoder.latent_dim = 8
    model_config.policy_network.hidden_dim = 16
    policy, _ = bc_trainer.build_model_for_config(model_config)
    return policy.eval()


def _mask_with(rng: np.random.Generator, size: int, chosen: int) -> np.ndarray:
    mask = rng.random(size) < 0.6
    mask[chosen] = True
    return mask


def _records(rng: np.random.Generator, count: int) -> list:
    """Random steps with varying candidate counts and every head used by
    some steps but not others."""
    cells = SIZE // 4
    records = []
    for i in range(count):
        candidates = int(rng.integers(1, 6))
        inputs = ModelInputs(
            spatial=rng.integers(0, 2, (len(SPATIAL_CHANNELS), SIZE, SIZE), dtype=np.uint8),
            flat=rng.standard_normal(len(FLAT_FEATURES)).astype(np.float32),
            candidate_ids=np.arange(candidates, dtype=np.int64),
            player_features=rng.standard_normal((candidates, len(PLAYER_FEATURES))).astype(
                np.float32
            ),
            candidate_cells=rng.integers(-1, candidates, (cells, cells)).astype(np.int16),
        )
        action = int(rng.integers(len(ACTION_TYPES)))
        record = rl_train.StepRecord(
            inputs=rl_train.StoredInputs.pack(inputs),
            action=action,
            action_mask=_mask_with(rng, len(ACTION_TYPES), action),
            reward=float(rng.standard_normal()),
        )
        if i % 2 == 0:
            record.unit = int(rng.integers(len(UNIT_TYPES)))
            record.unit_mask = _mask_with(rng, len(UNIT_TYPES), record.unit)
        if i % 3 != 2:
            record.cell = int(rng.integers(cells * cells))
            record.cell_mask = _mask_with(rng, cells * cells, record.cell)
        if i % 3 != 1:
            record.player = int(rng.integers(candidates))
            record.player_mask = _mask_with(rng, candidates, record.player)
        if i % 4 != 3:
            record.bucket = int(rng.integers(len(AMOUNT_BUCKET_VALUES)))
        records.append(record)
    return records


def test_stored_inputs_round_trip_spatial_exactly() -> None:
    rng = np.random.default_rng(0)
    spatial = rng.integers(0, 2, (len(SPATIAL_CHANNELS), 37, 23), dtype=np.uint8)
    inputs = ModelInputs(
        spatial=spatial,
        flat=np.zeros(len(FLAT_FEATURES), dtype=np.float32),
        candidate_ids=np.zeros(1, dtype=np.int64),
        player_features=np.zeros((1, len(PLAYER_FEATURES)), dtype=np.float32),
        candidate_cells=np.zeros((1, 1), dtype=np.int16),
    )
    stored = rl_train.StoredInputs.pack(inputs)
    assert stored.spatial_bits.nbytes * 6 < spatial.nbytes
    unpacked = stored.spatial()
    assert unpacked.dtype == np.uint8
    np.testing.assert_array_equal(unpacked, spatial)


def test_batched_log_probs_match_one_step_at_a_time() -> None:
    torch.manual_seed(0)
    policy = _tiny_policy()
    records = _records(np.random.default_rng(1), 9)
    with torch.no_grad():
        batched = rl_train.batch_log_probs(policy, records)
        single = torch.cat([rl_train.batch_log_probs(policy, [r]) for r in records])
    assert batched.shape == (len(records),)
    assert torch.isfinite(batched).all()
    torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-5)


def _value_head(policy: torch.nn.Module) -> torch.nn.Module:
    return rl_train.ValueHead(policy.hidden_dim)


def _ppo_settings(monkeypatch: pytest.MonkeyPatch, **settings: object) -> None:
    for name, value in settings.items():
        monkeypatch.setattr(rl_train, name, value)


def test_evaluate_batched_matches_one_step_at_a_time() -> None:
    torch.manual_seed(0)
    policy = _tiny_policy()
    value_head = _value_head(policy)
    records = _records(np.random.default_rng(4), 9)
    with torch.no_grad():
        batched = rl_train.evaluate(policy, records, value_head)
        single = [rl_train.evaluate(policy, [r], value_head) for r in records]
    for i, name in enumerate(("log_probs", "entropy", "values")):
        torch.testing.assert_close(
            batched[i], torch.cat([s[i] for s in single]), rtol=1e-5, atol=1e-5, msg=name
        )


def test_action_entropy_covers_only_legal_actions() -> None:
    torch.manual_seed(0)
    policy = _tiny_policy()
    records = _records(np.random.default_rng(5), 6)
    only_one = np.zeros(len(ACTION_TYPES), dtype=bool)
    only_one[records[0].action] = True
    records[0].action_mask = only_one
    with torch.no_grad():
        _, entropy, values = rl_train.evaluate(policy, records)
    assert values is None
    torch.testing.assert_close(entropy[0], torch.tensor(0.0), atol=1e-6, rtol=0)
    for record, value in zip(records, entropy):
        assert 0.0 <= value.item() <= np.log(record.action_mask.sum()) + 1e-5


def test_gae_for_a_finished_game_and_one_cut_off_by_the_step_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    _ppo_settings(monkeypatch, GAMMA=0.9, GAE_LAMBDA=0.5)
    rewards = torch.tensor([1.0, 0.0, 2.0])
    values = torch.tensor([0.5, 1.0, 1.5])

    def by_hand(after_end: float) -> list[float]:
        deltas = [
            1.0 + 0.9 * 1.0 - 0.5,
            0.0 + 0.9 * 1.5 - 1.0,
            2.0 + 0.9 * after_end - 1.5,
        ]
        a2 = deltas[2]
        a1 = deltas[1] + 0.45 * a2
        a0 = deltas[0] + 0.45 * a1
        return [a0, a1, a2]

    # Finished: nothing follows the last step.
    advantages, targets = rl_train.gae(rewards, values, ended=True)
    torch.testing.assert_close(advantages, torch.tensor(by_hand(0.0)))
    torch.testing.assert_close(targets, advantages + values)
    # Cut off: the rest of the game is estimated from the last value.
    advantages, _ = rl_train.gae(rewards, values, ended=False)
    torch.testing.assert_close(advantages, torch.tensor(by_hand(1.5)))


def test_first_ppo_pass_starts_at_the_policy_that_played(monkeypatch: pytest.MonkeyPatch) -> None:
    """One minibatch holding every step: its ratio is measured before any
    optimizer step, so it must be exactly 1 — no KL, nothing clipped."""
    _ppo_settings(monkeypatch, PPO_EPOCHS=1, PPO_MINIBATCH=1000, UPDATE_BATCH=4)
    torch.manual_seed(0)
    policy = _tiny_policy()
    before = copy.deepcopy(policy.state_dict())
    value_head = _value_head(policy)
    optimizer = torch.optim.Adam(
        [{"params": policy.parameters(), "lr": 1e-3}, {"params": value_head.parameters(), "lr": 1e-3}]
    )
    records = _records(np.random.default_rng(6), 11)
    stats = rl_train.ppo_update(
        policy, value_head, optimizer, [records], [True], np.random.default_rng(0)
    )
    assert stats is not None and stats.epochs == 1
    assert abs(stats.approx_kl) < 1e-5
    assert stats.clip_fraction == 0.0
    assert all(np.isfinite([stats.policy_loss, stats.value_loss, stats.entropy]))
    assert any(not torch.equal(v, before[k]) for k, v in policy.state_dict().items())


def test_ppo_stops_early_once_the_policy_moves_past_target_kl(monkeypatch: pytest.MonkeyPatch) -> None:
    _ppo_settings(monkeypatch, PPO_EPOCHS=4, PPO_MINIBATCH=3, UPDATE_BATCH=3, TARGET_KL=1e-9)
    torch.manual_seed(0)
    policy = _tiny_policy()
    value_head = _value_head(policy)
    optimizer = torch.optim.SGD(
        [{"params": policy.parameters(), "lr": 1.0}, {"params": value_head.parameters(), "lr": 0.1}]
    )
    records = _records(np.random.default_rng(7), 12)
    stats = rl_train.ppo_update(
        policy, value_head, optimizer, [records], [True], np.random.default_rng(0)
    )
    assert stats is not None and stats.epochs == 1


def test_value_head_learns_without_touching_the_policy() -> None:
    torch.manual_seed(0)
    policy = _tiny_policy()
    value_head = _value_head(policy)
    records = _records(np.random.default_rng(8), 6)
    _, _, values = rl_train.evaluate(policy, records, value_head)
    (values - 5.0).pow(2).mean().backward()
    assert all(p.grad is None or not p.grad.any() for p in policy.parameters())
    assert any(p.grad is not None and p.grad.any() for p in value_head.parameters())


def test_repeated_ppo_updates_fit_the_value_head(monkeypatch: pytest.MonkeyPatch) -> None:
    _ppo_settings(monkeypatch, PPO_EPOCHS=4, PPO_MINIBATCH=1000, UPDATE_BATCH=6, TARGET_KL=1e9)
    torch.manual_seed(0)
    policy = _tiny_policy()
    value_head = _value_head(policy)
    optimizer = torch.optim.Adam(
        [{"params": policy.parameters(), "lr": 0.0}, {"params": value_head.parameters(), "lr": 1e-2}]
    )
    records = _records(np.random.default_rng(9), 6)
    losses = [
        rl_train.ppo_update(policy, value_head, optimizer, [records], [True], np.random.default_rng(i)).value_loss
        for i in range(15)
    ]
    assert losses[-1] < 0.5 * losses[0], losses


def test_ppo_update_skips_empty_games() -> None:
    torch.manual_seed(0)
    policy = _tiny_policy()
    value_head = _value_head(policy)
    before = copy.deepcopy(policy.state_dict())
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    assert rl_train.ppo_update(policy, value_head, optimizer, [[], []], [True, False]) is None
    for name, value in policy.state_dict().items():
        assert torch.equal(value, before[name])


def test_value_head_is_saved_beside_its_policy_checkpoint() -> None:
    assert rl_train.value_path(Path("runs/latest.pt")) == Path("runs/latest_value.pt")
    assert rl_train.value_path(Path("runs/best.pt")) == Path("runs/best_value.pt")


def _small_curriculum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rl_train, "CURRICULUM", [("Easy", 1), ("Medium", "default"), ("Hard", "default")])
    monkeypatch.setattr(rl_train, "PROMOTE_WINDOW", 4)
    monkeypatch.setattr(rl_train, "PROMOTE_WIN_RATE", 0.5)


def test_curriculum_waits_for_a_full_window(monkeypatch: pytest.MonkeyPatch) -> None:
    _small_curriculum(monkeypatch)
    curriculum = rl_train.Curriculum()
    assert not curriculum.record([True, True, True])  # 3 of 3, but only 3 games
    assert curriculum.level == 0
    assert curriculum.record([True])  # 4 of 4
    assert curriculum.level == 1
    assert curriculum.stage == ("Medium", "default")
    assert curriculum.results == []  # the record starts over at the new level


def test_curriculum_judges_only_the_most_recent_games(monkeypatch: pytest.MonkeyPatch) -> None:
    _small_curriculum(monkeypatch)
    curriculum = rl_train.Curriculum()
    assert not curriculum.record([False, False, False, False])  # 0 of 4
    assert not curriculum.record([True])  # last 4: 1 win
    assert curriculum.record([True])  # last 4: 2 wins = 50%
    assert curriculum.level == 1


def test_curriculum_stays_on_its_last_level(monkeypatch: pytest.MonkeyPatch) -> None:
    _small_curriculum(monkeypatch)
    curriculum = rl_train.Curriculum(level=2)
    assert not curriculum.record([True] * 8)
    assert curriculum.level == 2
    assert curriculum.is_last


def test_defense_posts_are_masked_once_it_has_its_allowance() -> None:
    from types import SimpleNamespace

    post = rl_train.DEFENSE_POST
    mask = np.ones(len(rl_train.UNIT_TYPES), dtype=bool)
    me = SimpleNamespace(smallID=1, numTilesOwned=200)  # 20% of 1000: 4 allowed

    def limited(posts: int, owner: int = 1, land: int | None = 1000) -> np.ndarray:
        units = [SimpleNamespace(ownerSmallID=owner, type="Defense Post") for _ in range(posts)]
        units.append(SimpleNamespace(ownerSmallID=1, type="City"))
        return rl_train.limit_defense_posts(mask, SimpleNamespace(units=units), me, land)

    assert limited(3)[post]
    assert not limited(4)[post]
    assert limited(4).sum() == mask.sum() - 1  # nothing else taken out
    assert limited(10, owner=2)[post]  # someone else's posts don't count
    assert limited(10, land=None)[post]  # no land count: no limit
    assert mask[post]  # the caller's mask isn't changed


def test_tribes_cant_be_asked_for_an_alliance() -> None:
    from types import SimpleNamespace

    tick = SimpleNamespace(
        players=[
            SimpleNamespace(smallID=2, type="BOT"),
            SimpleNamespace(smallID=3, type="NATION"),
        ]
    )
    ids = np.array([2, 3, 0])  # 0: padding
    mask = np.array([True, True, False])
    for name in ("allianceRequest", "allianceExtension"):
        action = rl_train.ACTION_TYPES.index(name)
        assert rl_train.no_tribe_alliances(mask, action, ids, tick).tolist() == [False, True, False]
    attack = rl_train.ACTION_TYPES.index("attack")
    assert rl_train.no_tribe_alliances(mask, attack, ids, tick).tolist() == [True, True, False]


def _spatial(mine: np.ndarray, ally: np.ndarray | None = None) -> np.ndarray:
    spatial = np.zeros((len(rl_train.SPATIAL_CHANNELS), *mine.shape), dtype=np.uint8)
    spatial[rl_train.SPATIAL_CHANNELS.index("owned_by_viewer")] = mine
    if ally is not None:
        spatial[rl_train.SPATIAL_CHANNELS.index("owned_by_ally")] = ally
    return spatial


def test_near_friendly_land_is_a_square_around_own_and_ally_land() -> None:
    mine = np.zeros((10, 10), dtype=bool)
    mine[0, 0] = True
    ally = np.zeros((10, 10), dtype=bool)
    ally[9, 9] = True
    near = rl_train.near_friendly_land(_spatial(mine, ally), radius=2)
    assert near[:3, :3].all() and near[7:, 7:].all()
    assert near.sum() == 18  # two 3x3 corners of a 5x5 square
    assert not near[5, 5]


def test_nukes_cant_be_aimed_where_the_blast_reaches_its_own_land() -> None:
    """Measured: its nukes were landing on its own territory."""
    mine = np.zeros((100, 100), dtype=bool)
    mine[:, :20] = True  # its land: the first 20 columns
    spatial = _spatial(mine)
    targets = ~mine  # anywhere not its own, as encode_tile_target_mask allows
    atom = rl_train.no_friendly_fire(targets, spatial, "Atom Bomb")
    assert not atom[:, :50].any()  # within 30 of column 19
    assert atom[:, 50:].all()
    assert not rl_train.no_friendly_fire(targets, spatial, "Hydrogen Bomb").any()  # 100 tiles
    assert (rl_train.no_friendly_fire(targets, spatial, "City") == targets).all()


def test_no_boats_while_the_army_is_below_the_reserve() -> None:
    from types import SimpleNamespace

    mask = np.ones(len(rl_train.ACTION_TYPES), dtype=bool)
    boat = rl_train.BOAT

    def limited(troops: float, max_troops: float | None = 100_000.0) -> np.ndarray:
        me = SimpleNamespace(troops=troops, maxTroops=max_troops)
        return rl_train.no_boats_when_drained(mask, me)

    assert not limited(29_000.0)[boat]  # below the 30% line
    assert limited(29_000.0).sum() == mask.sum() - 1  # nothing else taken out
    assert limited(30_000.0)[boat]
    assert limited(5_000.0, max_troops=None)[boat]  # no engine max: no limit
    assert mask[boat]  # the caller's mask isn't changed


def test_troop_donations_are_masked() -> None:
    mask = np.ones(len(rl_train.ACTION_TYPES), dtype=bool)
    limited = rl_train.no_troop_donations(mask)
    assert not limited[rl_train.DONATE_TROOPS]
    assert limited.sum() == mask.sum() - 1
    assert mask[rl_train.DONATE_TROOPS]  # the caller's mask isn't changed


def test_harder_levels_get_longer_games(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rl_train, "STEPS_BY_DIFFICULTY", {"Hard": 3000})
    assert rl_train.steps_for(("Hard", "default"), 2000) == 3000
    assert rl_train.steps_for(("Easy", "default"), 2000) == 2000
    assert rl_train.steps_for(None, 2000) == 2000


@pytest.mark.parametrize(
    ("won", "largest", "succeeded"),
    [
        (True, False, True),
        (False, True, False),  # lost, even if it was big at the end
        (None, True, True),  # step cap as the largest player
        (None, False, False),
    ],
)
def test_what_counts_as_a_success(won: bool | None, largest: bool, succeeded: bool) -> None:
    result = rl_train.EpisodeResult(
        seed=0, records=[], counts=Counter(), won=won, tiles=0, gold=0.0, largest=largest
    )
    assert result.succeeded is succeeded


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_batched_log_probs_match_between_cpu_and_gpu() -> None:
    torch.manual_seed(0)
    policy = _tiny_policy()
    records = _records(np.random.default_rng(3), 7)
    with torch.no_grad():
        on_cpu = rl_train.batch_log_probs(policy, records)
        on_gpu = rl_train.batch_log_probs(copy.deepcopy(policy).cuda(), records)
    assert on_gpu.device.type == "cuda"
    torch.testing.assert_close(on_gpu.cpu(), on_cpu, rtol=1e-4, atol=1e-4)
