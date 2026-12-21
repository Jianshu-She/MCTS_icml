---
status: done
parent: methods
depends-on: []
updated: 2026-12-21
---

# TreePO

**Outcome** — Native TreePO and DAPO launchers passed the 2026-12-21 CPU checks below.

## Problem

Bring TreePO's segment sampler and training recipe into the per-method layout.

## What we did

See the [method guide](../../../../methods/treepo/README.md) for the locked environment, data,
training commands, checkpoint layout and five standalone evaluation modes.

### Decisions

- User requested starting with the official Git repository. Agent selected its HEAD and excluded
  the upstream runtime environment file containing a hardcoded credential and machine paths.

- Agent kept the upstream exact-answer bootstrap vote and both arms' 16-path rollout budgets.
  The engine seed is separate from the per-request seed. The launcher uses the sampler's default
  512-token fallback window because the upstream negative value can invalidate the random range.
  See [TreePO evaluation](../knowledge/evaluation.md#treepo) for the import and local changes.

## History

### 2026-12-21 — Offline MATH500 quality check

The earlier TreePO project recorded downloading `m-a-p/TreePO-Qwen2.5-7B` revision
`204250e4c87c6ba23bbefa819a4b340595cb8351`. Its local checkpoint folder was empty and
this account could not access the other documented location. Reused archived predictions.
No weights downloaded, new generation, training or Slurm submissions.

Replaced the archived direct majority with the vendored TreePO bootstrap reducer on the same
extracted answers and correctness labels. All three archives match the 500 question IDs and
gold answers in `datasets/eval/minimal_math500.jsonl` and have 16 paths each. Single generation
seed 0, bootstrap seed 42 with 1,000 resamples per question.

| Archive under `../treepo/outputs/` | Original job | Direct vote | Bootstrap maj@16 |
| --- | --- | ---: | ---: |
| `evalproto_iid16_full500_t06` | 481023 | 85.40% | 85.1734% |
| `iid16_full500_t10_shadow` | 481017 | 85.40% | 85.0482% |
| `tree16_full500_t10_shadow` | 476416 | 84.60% | 84.4178% |

The first row uses the upstream sequential evaluation example (temperature 0.6 and 16,384 response
tokens). The [paper's Table 2](https://arxiv.org/pdf/2508.17445#page=8) reports 85.34% sequential
and 85.23% for the 8 × 2,048 tree with b = 8. The archived tree used 14 × 512 with a random first
split up to eight. This replay checks vote aggregation only. It does not verify the new generation
launcher, extraction or grading.

Run at `04fdd75` with the uncommitted TreePO import from `f0555239`. CPU replay script, diff,
metric source, uv lock, generation configs and per-question scores in `outputs/treepo-replay-20261221/`.
Inputs are each archive's `merged/{requests,scored}.jsonl`.

### 2026-12-21 — CPU checks

Verified 244 Git archive paths with one local change for the vLLM engine seed. Both training arms
and all five generation modes compose in Hydra. Comparing the launcher against the upstream script
revealed the YAML default of zero for the overlength penalty. Restored the script's factor of 1.0
on both arms and added an assertion. All five tests passed, including matching all 500 MATH500
prompts, IDs and answers after conversion, synthetic grading and rejection of incomplete generations.
No training or GPU inference ran.

### 2026-12-21 — Upstream identification

The official Git remote and the clean local clone both reported
`f05552394e734ea2838cf9e3b8191f5093319dcf`. Used the Git revision as the import source.
