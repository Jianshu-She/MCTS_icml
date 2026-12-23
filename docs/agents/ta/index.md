# Agent index

Workflow version: 4

Read this first, then run `git log --oneline -15`. See the [project brief](README.md#project-brief).
Re-read this file before editing and update only your own rows.

## Active

| Feature | Status | Next step |
| --- | --- | --- |
| [A100 profiling](work/a100.md) | in progress | Check batch sweep 24348 |
| [TreeRL 1.5B on A100](work/treerl-a100.md) | planned | Reproduce H200 job 25210 on four A100s for 100 updates |
| [1.5B DAPO](work/dapo-1.5b.md) | in progress | Check MATH500 inference 25595 and verify all four W&B runs |
| [TreeRL 1.5B training and evaluation](work/treerl-1.5b.md) | in progress | Check job 25607 and verify four step-100 online scores in W&B |

## Read before

- Always use Conventional Commits for commit messages. Write a short imperative subject,
  such as `fix: handle empty batches` or `docs(inference): clarify profiling steps`.
- For checkpoint comparisons, see [1.5B and 7B results](knowledge/results.md); it also lists [where results are stored](knowledge/results.md#where-results-are-stored).
- For evaluation or grading, read [evaluation procedures](knowledge/evaluation.md).
- For W&B, follow the [group, run name and saved workspace rules](knowledge/results.md#wb-checkpoint-logging).
- For the seed 45 reproduction, read the [completed run record](work/readme-1.5b.md).
- For latency comparisons, read the [conference response and Tables A–B](knowledge/conference-response.md), [backlog](TODO.md) and [local protocol](../../../methods/treerl/inference/LATENCY.md).
- Get explicit user approval for the specific job before submitting it, including debug jobs.
  For Slurm submissions, consult `docs/slurm.local.md` locally. Keep personal account details out of shared notes.
