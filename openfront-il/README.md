# openfront-il

A full-stack learning pipeline for an [OpenFront.io](https://openfront.io)
agent, covering both training stages end to end:

1. **Imitation learning (IL)**: behavior cloning on replays of real human games.
2. **Reinforcement learning (RL)**: PPO fine-tuning of the cloned policy in
   live games on the real engine, against progressively stronger opponents.

Both stages are complete. The project as a whole is a prototype under active
development: prioritize clarity and correctness of the pipeline shape over
performance or scale.

## Pipeline

```
fetch (Node)  ─▶  replay (Node, real engine)  ─▶  snapshots (JSONL/binary)
                                                        │
                                                        ▼
                                        featurize (Python) ─▶ processed tensors
                                                        │
                                                        ▼
                                        train (Python, behavior cloning)
                                                        │
                                                        ▼
                                        evaluate (Python) ─▶ held-out report
                                                        │
                                                        ▼
                                        IL checkpoint (bc.pt)
                                                        │
                                                        ▼
                      RL fine-tune (Python + live engine, PPO) ─▶ latest.pt / best.pt
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full data-flow diagram and the
reasoning behind the Node/Python split, and
[docs/imitation_learning_plan.md](docs/imitation_learning_plan.md) for the BC
methodology the IL stage implements.

## Why two languages

- **Node/TypeScript** is the only place that can run the actual OpenFront
  game engine (`engine/`) — the deterministic simulation only exists in
  TS/JS. This is a hard constraint, not a stylistic choice.
- **Python** (`src/openfront_il/`) does everything downstream of raw
  snapshots: featurization, modeling, training, evaluation. RL training
  (`RL_train.py`, `src/openfront_rl/`) is Python too.
- The two sides talk **only through files on disk** (JSON/JSONL/Parquet
  under `data/`). No RPC, no shared memory, no cross-language calls at
  runtime. See `data/README.md` for the stage contract. The one exception
  is live play, which needs interactive reset/step and runs the engine as a
  subprocess. RL training and `scripts/06_play_live.py` do this through
  `src/openfront_il/agent/live_game.py`; `src/openfront_il/env/` is a separate
  client that drives `engine/bridge/src/ilDaemon.ts` (see its README).

## Quickstart

```bash
# 1. Node side: install the engine bridge deps and pull the vendored engine
npm install
git submodule update --init --recursive

# 2. Python side (resolves torch against the CUDA wheel index so training
#    uses a GPU when one is present, falling back to CPU otherwise)
make install

# 3. IL: run the pipeline stage by stage (see Makefile for exact targets)
make fetch          # engine/bridge/src/fetchGame.ts -> data/raw/
make replay          # engine/bridge/src/replayGame.ts -> data/snapshots/
make build-dataset   # src/openfront_il/features/dataset_builder.py -> data/processed/
make train           # src/openfront_il/training/bc_trainer.py -> checkpoint
make eval            # src/openfront_il/evaluation/held_out_report.py -> docs report

# 4. RL: fine-tune the IL checkpoint with PPO. Starts from bc.pt, or resumes
#    from latest.pt if it exists; runs until you stop it. BC training saves
#    best.pt, which RL later overwrites, so copy it to bc.pt first
cp checkpoints/best.pt checkpoints/bc.pt
python RL_train.py

# 5. Watch a checkpoint play, under the same action masks RL trains with
python scripts/06_play_live.py --rl-masks
```

Each IL stage is independently runnable and testable — see `tests/README.md`.

## Repository layout

| Path | Responsibility |
|---|---|
| `engine/` | Only place allowed to touch the real OpenFront engine |
| `data/` | Immutable, staged pipeline artifacts (raw → snapshots → processed) |
| `src/openfront_il/` | IL stage and shared code: ingestion orchestration, featurization, models, training, evaluation, live play |
| `src/openfront_rl/` | RL stage: Gymnasium env, rewards, action masks, per-game board stats |
| `RL_train.py` | RL entry point: PPO loop, value head, opponent curriculum, and its hyperparameters |
| `configs/` | IL hyperparameters and run configuration |
| `scripts/` | Thin CLI entry points that wire up `src/` and `engine/bridge` |
| `tests/` | Unit + integration tests, mirrors `src/` layout |
| `docs/` | Methodology write-up and RL handoff spec |

## Status

Prototype under active development, with both the IL and RL stages complete.
See section-by-section READMEs in each directory for the contract of that
layer before adding code to it.
