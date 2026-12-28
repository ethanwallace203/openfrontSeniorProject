# docs/

## Responsibility

Prose documentation that doesn't belong inline in code: the imitation
learning methodology spec (written *before* training code, and treated as
the spec that code implements against), the live play plan, and the IL-to-RL
handoff document.

## Contract

| File | Purpose |
|---|---|
| `imitation_learning_plan.md` | BC methodology: what counts as expert data, action-space taxonomy and loss weighting, class-imbalance handling, train/val/test split strategy, success criteria. Written before `training/` code, treated as a spec. |
| `rl_handoff.md` | What the RL stage (`RL_train.py`, `src/openfront_rl/`) takes from the IL stage: checkpoint format, observation/action encoder interfaces, which parts of the policy network are reused and which start from scratch. |
| `live_play_plan.md` | The original plan for getting the BC policy into live games. Kept as a design record; the built version differs in places (see the note at its top). |

Evaluation reports produced by
`src/openfront_il/evaluation/held_out_report.py` may also be written here
(or to a configurable output directory — see that package's README) as
dated markdown files, not overwriting the documents above.
