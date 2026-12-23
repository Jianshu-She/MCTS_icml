# 1.5B and 7B results on MATH500

All local scores below cover the same 500 questions, with a single evaluation seed
(`20250906`). No [MATH-4.5K](evaluation.md#math-45k) results are available.
The main tables use the repository grader. See [evaluation procedures](evaluation.md)
for the voting and timing definitions.

## 1.5B greedy and Tree30 reproduction

Qwen2.5-Math-1.5B-Instruct, training seed 45, update 50. Accuracy is shown as correct answers
out of 500 and as a percentage. The external reference is the [released table](../../../../methods/treerl/results/math500/table.txt).

| Training | Decoding | Local | External reference | Job |
| --- | --- | ---: | ---: | ---: |
| TreeRL | Greedy | 351 (70.2%) | 351 (70.2%) | 24308 |
| TreeRL | Tree30 | 387 (77.4%) | 386 (77.2%) | 24308 |
| Chain | Greedy | 357 (71.4%) | 357 (71.4%) | 24309 |
| Chain | Tree30 | 377 (75.4%) | 377 (75.4%) | 24309 |

TreeRL scored 1.2 percentage points below chain training with greedy decoding and
2.0 points above it with Tree30. The [run record](../work/readme-1.5b.md) documents
13 changed correctness labels in the TreeRL Tree30 run. The other three rows matched
question by question. The [external results across 19 matched pairs](../../../../methods/treerl/results/math500/table.txt)
give context for this selected checkpoint.

### H200 NVL with the locked uv environment

Job 25131 repeated both checkpoints on MATH500 with the same single evaluation seed. All 1,000
greedy responses matched the saved H200 runs. Three Tree30 winning answers changed, all for the
chain-trained model. Only one grade changed, on `test/precalculus/1082.json`. Both environments
agreed when grading the same saved answers. See the [run record](../work/layout-uv.md#2026-12-21--repeated-15b-inference-in-uv-on-an-h200-nvl).

| Decoding | Tree in uv | Chain in uv | Tree − chain in uv | Saved H200 gap | Published gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 351 (70.2%) | 357 (71.4%) | −6 | −6 | −6 |
| Tree30 | 387 (77.4%) | 376 (75.2%) | +11 | +10 | +9 |

In a separate [paired logits check](../work/layout-uv.md#2026-12-21--compared-15b-logits-and-outputs-on-the-same-h200),
the two environments matched on every logit fingerprint and generated output for both checkpoints.
The check covered all 500 greedy questions and the last 30 Tree30 questions. Changing the Tree30
batch changes the sampling sequence, so the check cannot explain the earlier full-run discrepancy.

### Same checkpoints on A100-SXM4-40GB

The table above ran on H200s. On A100s the same checkpoints give different per-question labels; the uv env and the
original `mcts` conda env give identical outputs (all 500 greedy responses match). Single run each; details in the
[layout-uv record](../work/layout-uv.md).

| Training | Decoding | A100 (uv = `mcts`) | External reference | Labels changed vs reference |
| --- | --- | ---: | ---: | ---: |
| TreeRL | Greedy | 355 (71.0%) | 351 (70.2%) | 22 |
| TreeRL | Tree30 | 380 (76.0%) | 386 (77.2%) | 28 |
| Chain | Greedy | 359 (71.8%) | 357 (71.4%) | 22 |
| Chain | Tree30 | 375 (75.0%) | 377 (75.4%) | 30 |

Tree minus chain on A100: greedy −4, Tree30 +5 (reference: −6, +9).

### H200 NVL versus A100-SXM4-40GB

Both uv runs used the same 500 questions, seed 45 step 50 checkpoints and evaluation seed
20250906. The comparison pairs predictions by question ID. Different answers count exact string
changes. Different grades count changes in correctness under the repository grader.

| Training | Decoding | H200 correct | A100 correct | Different response texts | Different answers | Different grades |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TreeRL | Greedy | 351 | 355 | 230 | 64 | 22 |
| TreeRL | Tree30 | 387 | 380 | 497 | 81 | 33 |
| Chain | Greedy | 357 | 359 | 214 | 57 | 22 |
| Chain | Tree30 | 376 | 375 | 499 | 80 | 29 |

## TreeRL 1.5B checkpoint validation

Single training seed 45, job 25210, MATH500 on H200 NVL. The [TreeRL-H200
workspace](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm) reads
the final metrics from each checkpoint run.

| Update | Greedy | Tree30 | IID16 maj@16 | Tree16 maj@16 | Tree16 mean@16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 71.8% | 76.2% | 73.74% | 72.45% | 64.44% |
| 50 | 71.2% | 76.2% | 74.45% | 73.37% | 67.95% |
| 70 | 70.4% | 75.0% | 75.00% | 74.19% | 68.81% |
| 100 | 70.4% | 77.2% | 74.95% | 73.62% | 69.43% |

Slurm job `25371` completed [Tree16 validation](evaluation.md#paper-validation-on-math500)
on one H200 NVL on 2026-12-22. All five scores per update matched the W&B
checkpoint runs. The four updates ran with evaluation seed 20250906, BF16, vLLM 0.8.5 V0, temperature
1.2, top-p 0.95, 1,024 tokens per path and 1,000 votes per question (seed 42).
The publisher adds both Tree16 scalars and files under `tree16/` to the same
inference runs. Check each `step_NNN/verified.json` for upload verification.
Logs and frozen scripts are under `outputs/treerl/seed45_tree/eval/tree16-25210/`
at `cfa8b2e` with the saved sources and diff in `provenance/`.

## W&B checkpoint logging

In [mcts-icml](https://wandb.ai/timur-aisin-mbzuai/mcts-icml), use one group
per **base model, training method and GPU model**. Set
`group=<base-model>-<training-method>-<GPU-model>`. Use the model name without
the organization or local path. Drop the GPU vendor and replace spaces with
hyphens. Keep the seed, GPU count, Slurm job ID, dataset and decoder in run metadata.

| Group | Saved workspace |
| --- | --- |
| `Qwen2.5-Math-1.5B-Instruct-TreeRL-H200-NVL` | [TreeRL-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm) |
| `Qwen2.5-Math-1.5B-Instruct-DAPO-H200-NVL` | [DAPO-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=kmsbsbayr83) |

The training method follows the weights. For example, IID16 sampling on TreeRL
weights belongs in the TreeRL group. The chain baseline uses `RLOO`.

### Runs within a group

Keep training and inference in separate runs. Prefix the display name with the
job type and a hyphen. Keep each run ID stable across renames and resumes.

| `job_type` | Display name | Example |
| --- | --- | --- |
| `training` | `training-<run>` | [training-seed45_tree](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree-3839171120) |
| `inference` | `inference-<run>-<dataset>-step-<NNN>` | [inference-seed45_tree-MATH500-step-020](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/eval-treerl-25210-25330-20) |

Use one inference run per checkpoint and dataset. Record the training run ID,
weight checksum, decoding settings and numeric optimizer update (`checkpoint_step`).
Add new decoders to the same inference run. Preserve its history, per-question
tables and artifacts. Log final full-dataset accuracy as a scalar fraction from
0 to 1 for each decoder. MATH500 uses `math500/greedy_accuracy`,
`math500/tree30_accuracy` and `math500/iid16_accuracy` (bootstrap maj@16).

### Saved workspace per group

**Do not create summary runs.** Save one view per group with a short display
name such as `TreeRL-H200` or `DAPO-H200`. Keep the full group name in the filter.
Filter by the exact group and `job_type=inference` so future checkpoints appear
automatically. Sort by `checkpoint_step` ascending. Pin the step, accuracy columns
and training seed. Plot each decoder's accuracy against `checkpoint_step` using
the final scalars from the inference runs. Keep a bar chart for comparing
decoders at each checkpoint.

## Where results are stored

- **W&B** — See [W&B checkpoint logging](#wb-checkpoint-logging) for training
  and inference. The earlier environment checks that combine multiple training
  methods remain in `inference-MATH500`.
- **TreeRL training traces** — In [seed 45 run files](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree-3839171120/files),
  `calibration/` contains both raw rank files, the schema guide, per-update CSV,
  summary and threshold replay. The W&B summary table is `calibration/by_update`.
- **Raw evaluation outputs** (`predictions.jsonl`, `summary.json`, `run.log`, `git.diff`): under the cluster's
  `$OUTPUT_ROOT` (`.env`; on this cluster `/nfs-stor/qirong.ho/ta/outputs/`), one folder per run. Not in git.
- **wandb** (`timur-aisin-mbzuai/mcts-icml`): training curves, one run per training run; evaluation results as
  artifacts. A100 env check: run `pgzfndnc`, artifact `math500-env-check-seed45-step50` (all four runs above).
  Download: `wandb artifact get timur-aisin-mbzuai/mcts-icml/math500-env-check-seed45-step50:latest`.
- **H200 NVL** — [W&B run quskj0lr](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/quskj0lr)
  and [artifact v0](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/artifacts/evaluation/math500-env-check-h200-seed45-step50/v0).
  The original and uv folders hold the full evaluations. The logits folder holds the separate diagnostic.
- **Checkpoints**: HF bucket `hf://buckets/timur-aisin/MCTS` under `treerl/<run>/` (`training/sync_outputs.sh`);
  the released 1.5B checkpoints are listed in the [README](../../../../README.md).
- **In git**: summaries only, in `methods/treerl/results/` (published per-question labels) and these docs.

## Six-response accuracy and latency

The authors report external 7B MATH500 results in the conference response.
See [Table A](conference-response.md#table-a) for latency and token counts and
[Table B](conference-response.md#table-b) for deadline accuracy. The rows below are local runs.

Each job used one NVIDIA H200 NVL, vLLM 0.8.5, temperature 1.2 and top-p 0.95.
The 1.5B jobs used the checkpoints above and a 1,024-token cap. The 7B jobs used
a 2,048-token cap and min-p 0.05. Bootstrap maj@6 resamples the six saved answers
1,000 times per question. The latency and deadline columns use the original vote.

| Checkpoint | Vote | Correct | Accuracy | Bootstrap maj@6 | Median latency | Mean tokens/question | Correct by 15 s | Job |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5B chain, step 50 | IID6 | 381 | 76.2% | 72.49% | 2.555 s | 3,155.0 | 76.2% | 24183 |
| 1.5B TreeRL, step 50 | Tree6 | 354 | 70.8% | 68.63% | 3.891 s | 2,277.6 | 70.8% | 24282 |
| 7B DAPO, step 200 | IID6 | 417 | 83.4% | 80.25% | 5.349 s | 3,700.6 | 81.4% | 24297 |
| 7B TreeRL, step 60 | Tree6 | 375 | 75.0% | 72.84% | 6.263 s | 2,354.1 | 72.4% | 24296 |

By 30 seconds, deadline accuracy equaled full accuracy in every row. At both sizes,
Tree6 generated fewer tokens and had higher median latency. Each comparison changes
both the checkpoint and decoding procedure, so these gaps cannot isolate either effect.

The 7B TreeRL model is Qwen2.5-7B-Instruct, seed 45. The provisional baseline is
`DAPO-MATH-step200-cbs-sweep-512-64`. The paper's 7B MATH500 comparison uses TreePO.
See the [protocol](../../../../methods/treerl/inference/LATENCY.md#7b-proxy-comparison-for-the-latency-study)
for checkpoint sources and differences from the paper.

## Exploratory 7B grading check

Rechecking the saved winners with LaTeX delimiters yielded **390/500 (78.0%)** for
Tree6 and **434/500 (86.8%)** for IID6. Tree6 gained 19 correct labels and lost 4.
IID6 gained 18 and lost 1. The check retained the original grade when parsing failed.
It left the original vote clusters intact. Treat these as a sensitivity check only.
The [backlog](../TODO.md) tracks the grading issue.

## Verify the latency table

Run from the repository root with the local job outputs present. Each directory
contains the checkpoint configuration and per-question JSONL.

```bash
.venv/bin/python methods/treerl/inference/latency_report.py --combined --bootstrap \
  outputs/iid6-24183 outputs/tree6-1.5b-24282 \
  outputs/iid6-dapo-7b-24297 outputs/tree6-7b-24296
```
