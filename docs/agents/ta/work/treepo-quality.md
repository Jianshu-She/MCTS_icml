---
status: in progress
parent:
depends-on: [treepo]
updated: 2026-12-21
---

# TreePO checkpoint quality

## Problem

Check the released more-diverse-initial-branching checkpoint against [TreePO Table 2](https://arxiv.org/pdf/2508.17445#page=8).
External MATH500 references are 85.34% for sequential sampling and 85.23% for the tree with b = 8.

## Decisions

- User approved a full inference-only comparison. No training or parameter search.
- Agent uses 16 paths, 1,000 bootstrap votes per question, seed 42, and changes only the sampler.
  Tree depth 8, segment length 2,048 and branching factor 8 follow Table 2. Temperature 0.6,
  prompt limit 2,048, response limit 16,384 and TP 2 follow the upstream evaluation script.
  Use one generation seed 0, MATH500 alone and smaller batches on available A100s.

## Next steps

1. Check job 511819 and `outputs/treepo-math500-204250e4/slurm-511819.log`.
2. Read `511819/comparison.md` under that output root and check the summaries against Table 2
   and the [archive replay](treepo.md). Report fresh scores separately from earlier measurements.

## History

### 2026-12-21 — Monitoring

Slurm reported job 511819 pending on priority. The batch job includes its own comparison step.
Verified the JSON and Markdown report calculation on synthetic data, including rejection of an
incomplete result. A separate notification task paused because its environment could not access
the cluster workspace. It has no role in evaluation or report generation.

### 2026-12-21 — Submitted the inference comparison

All four weight checksums matched the download metadata. The tokenizer's longest input was
819 tokens. All 500 prompt messages and gold labels matched the earlier TreePO benchmark
by ID. Six CPU tests passed, including Hydra composition for both new procedures.

Slurm rejected a stale node exclusion list before allocation. After limiting exclusions to
currently listed nodes, job 511819 entered the priority queue. One allocation, two A100s,
16 questions per batch, IID16 followed by Tree16. Run at `04fdd75` plus the captured code
under `outputs/treepo-math500-204250e4/code`, including `methods/treepo/uv.lock`. The same
output root contains `git.diff`, `eval.sbatch`, `commands.txt`, the frozen MATH500 Parquet,
SHA-256 manifests, Slurm log and per-job subdirectories. No training or remote tracking.

### 2026-12-21 — Checkpoint

Restored the official checkpoint at revision `204250e4c87c6ba23bbefa819a4b340595cb8351`.
The archived tree used shorter segments and different branching. Keep that comparison separate.
