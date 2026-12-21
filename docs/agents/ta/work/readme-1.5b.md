---
status: done
parent:
depends-on: []
updated: 2026-12-17
---

# Reproduce the 1.5B README comparison

**Outcome** — Three counts matched exactly. Tree-trained Tree30 gained one correct answer overall. See the 2026-12-17 history entry.

## Problem

The earlier six-response runs used different decoding budgets from the README. Check the published seed 45, update 50 results with the original procedures.

## What we did

[Slurm launcher](../../../../methods/treerl/inference/readme-1.5b.sbatch) evaluates each checkpoint on MATH500, then compares correctness by question ID with [reference labels](../../../../methods/treerl/results/math500/per_question_correct.json).

### Decisions

- User approved running both checkpoints with greedy and Tree30.
- Agent retained the repository grader and used one H200 per checkpoint.

## Next steps

None pending.

## History

### 2026-12-17 — Replicated the README grid

External baseline from the README at seed 45, update 50. Repeated both training arms under each decoding procedure, single seed. Counts are out of 500. Changed labels count questions whose correctness differed from the reference.

| Checkpoint | Deployment | Reference | Local | Changed labels |
| --- | --- | ---: | ---: | ---: |
| Tree | Greedy | 351 | 351 | 0 |
| Tree | Tree30 | 386 | 387 | 13 |
| Chain | Greedy | 357 | 357 | 0 |
| Chain | Tree30 | 377 | 377 | 0 |

Run provenance reconstructed after completion. Repository HEAD at documentation time was `a47f7ac`. The exact run diff was not archived.
Config in `inference/readme-1.5b.sbatch` and each output's `summary.json`. Training seed 45, evaluation seed 20250906.
Data in `datasets/eval/minimal_math500.jsonl`. Local `.venv`, vLLM V0, BF16, H200.
Slurm 24308 (tree) and 24309 (chain) completed with exit code 0. Raw outputs under
`outputs/readme-1.5b-24308/seed45_tree/eval/tree/step_050/` and
`outputs/readme-1.5b-24309/seed45_chain/eval/chain/step_050/`.
