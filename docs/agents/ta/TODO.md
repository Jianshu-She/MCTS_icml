# Backlog

Move a problem to the relevant feature's Next steps when a fix is planned.

### 2026-12-23 — Recheck the DAPO history export before using the SDK scanner

The [restored W&B run](work/dapo-1.5b.md#2026-12-23--restored-the-wb-history-for-training-job-25373)
has 100 verified updates. Use `run.history(samples=500, pandas=False)` for
this run until `scan_history()` returns each step once.

### 2026-12-23 — Check W&B finalization before the next DAPO training run

[Training 25373](work/dapo-1.5b.md#2026-12-23--verified-training-completion-and-diagnosed-the-evaluation-failure)
completed 100 updates. W&B recorded 98 and no exit event. Check that the
Ray worker flushes the final metrics and finishes W&B before it exits.

### 2026-12-22 — Revisit the 7B setup patch when needed (later)

The 1.5B training changes leave three hunks of `methods/treerl/qwen7b/patches/treerl_7b.patch`
unable to apply to the shared trainer. The 1.5B launcher does not use that patch.

### 2026-12-21 — Update the 1.5B reproduction launcher for the new layout

[`readme-1.5b.sbatch`](../../../methods/treerl/inference/readme-1.5b.sbatch) still expects the old
root environment, evaluator and reference paths. The [H200 comparison](work/layout-uv.md)
used the evaluator directly with `uv run --project methods/treerl --locked` from the repository root.

### 2026-12-17 — Future work on tree training and inference (later)

1. Retrain the baseline and tree models using the paper's training methods and update counts.
2. Rerun the full evaluation across benchmarks and decoders. Use the same questions,
   grading rules and inference budgets for each pair of models.
3. Look for stronger inference baselines in recent reinforcement learning papers.
   Test alternatives to greedy decoding at comparable cost.
4. Investigate whether a theorem can explain when tree voting helps. For example,
   under what conditions can a tree-trained model trail the baseline with greedy
   decoding but outperform it with tree voting?

### 2026-12-17 — Test early stopping during live inference (later)

The [offline replay](work/a100.md) found opportunities to skip paths. Measure whether
the saved generation time outweighs any extra sequential rounds. Compare full and
early-stopped voting within each decoder, starting with Tree6 and IID6. Hold the
checkpoint, questions, sampling settings, batch size and hardware fixed within each pair.

Stop only when the leading vote count exceeds the runner-up count plus all remaining
votes. Preserve the original clustering order and tie handling. Track changed answers,
accuracy, actual generated tokens (including partial paths), completed paths, latency
and throughput. Distinguish paths never launched from paths cancelled after starting.
This test is separate from the current batch-size sweep.

### 2026-12-17 — Paper reproduction gap 1. Too few training updates (later)

The [1.5B training script](../../../methods/treerl/training/train-1.5b.sh#L33) defaults to 50 optimizer updates per arm.
The [paper](../../../49567_Is_Tree_RL_Losing_to_Sta.pdf) specifies 100 for the 1.5B TreeRL vs DAPO
MATH500 pair (Section 3, p. 5, lines 230–238). The 200-update schedule applies only to the 7B
TreePO MATH500 pair. The README reproduction covers half the paper's 1.5B update budget.

### 2026-12-17 — Paper reproduction gap 2. Different 1.5B training baseline (later)

The [1.5B chain training script](../../../methods/treerl/training/train-1.5b.sh#L126-L128) uses REINFORCE with a
leave-one-out baseline (RLOO). The [paper](../../../49567_Is_Tree_RL_Losing_to_Sta.pdf)
pairs TreeRL with DAPO on MATH500 (Section 3, p. 5, lines 230–235). The existing 1.5B
chain results cannot establish how TreeRL compares with DAPO.

### 2026-12-17 — Answer equivalence affects voting and scoring (later)

The [7B grading check](knowledge/results.md#exploratory-7b-grading-check) documents the effect of LaTeX delimiters.
The reproduction retains the reference grader. The exploratory regrade of saved 7B winners left vote clusters unchanged.
A full comparison with a revised grader would need consistent clustering and scoring for both arms.

### 2026-12-17 — Conference Tables A and B lack exact reproduction settings (later)

The [conference response](knowledge/conference-response.md) confirms MATH500, one H200 per run,
vLLM with CUDA graphs and prefix caching, a cleared cache per procedure and end-to-end
timing including selection. The authors do not specify exact checkpoints, sampling parameters,
token caps or how scores were averaged. The [local 7B comparison](knowledge/results.md#six-response-accuracy-and-latency)
changes both checkpoint and decoding procedure, so the gap cannot isolate a decoding effect.

### 2026-12-17 — MATH-4.5K overlaps local training prompts (blocking for held-out claims)

Of 4,500 questions in `datasets/eval/minimal_math4500.jsonl`, 123 match the text of prompts in
`datasets/train/minimal_1600.jsonl` exactly. Actual checkpoint exposure is unknown. The full split
is preserved. Agree on the evaluation protocol before claiming training disjointness.
See [dataset provenance](knowledge/evaluation.md#math-45k).
