# 7B one-to-one runs (Qwen2.5-7B-Instruct, MATH train -> MATH test)

For 14B training, see the [eight-hour H200 job and startup fixes](../../../docs/treerl-14b-h200.md).
For a single three-update job, see the [7B and 14B H200 timing pilot](PILOT.md).
For the separate **8,192-token H200 setup**, see [TreeRL 7B on H200](H200.md).
It includes the original paper's distilled 7B and the draft's 7B Instruct as separate launch options.
The settings below describe the earlier 2,048-token runs.

Base model: Qwen2.5-7B-Instruct with the Qwen2.5-Math system prompt (`training/build_mathsys_view.py`). Shared settings:
16 prompts per update from `data/math_train_1600.jsonl`, T 1.2, top-p 0.95, response cap 2048 tokens, KL 0,
weight decay 0.1, constant LR after a 5% warmup, ZeRO-2 bf16, 4 GPUs, a checkpoint every 10 updates.

| Variant | min-p | Credit for capped paths | LR | Updates | Released pairs |
| --- | --- | --- | --- | --- | --- |
| `m7i` | 0.05 | 0 | 1.5e-6 | 60 | #4, #5 |
| `m7p` | 0 | -1 (TreeRL default) | 1.5e-6 | 60 | none |
| `lr5` | 0 | -1 | 5e-6 | 100 | #6 |

```
patches/treerl_7b.patch   changes to the repo-root openrlhf/ and train_reinforce_ray.py (min-p, capped-path credit,
                          actor/reference colocation, ZeRO group split, preemption resume); setup_code.sh applies it
                          to a copy in build/
training/                 train-7b.sh <variant> <tree|chain> <seed>, ray_entry.py, build_mathsys_view.py
eval/                     evaluate_m7.py (greedy + Tree30), eval.sh <variant> <model> <set> <run_dir> <method> <step>
grading/strict_grader.py  strict grader (math_verify; truncated answers without \boxed{} get no credit; Tree30 re-vote)
analysis/                 screen.py (MATH500 screen, held-out 500 confirmation), convince.py (MATH-ext 1704 check),
                          plot_mismatch.py + mismatch_counts.json -> mismatch_checkpoints.png
data/                     math_train_1600, math500, math_heldout500, math_heldout_ext (1,704) jsonl, SHA256SUMS,
                          build_data.py / build_ext_data.py (how the splits were built; MATH is MIT-licensed)
```

Rules (fixed before any result). Screen on MATH500, stored or strict grader: within a run, greedy ≤ −5 and Tree30 ≥ +3;
tree vs chain at the same update, greedy ≤ −6 and Tree30 ≥ −2. Confirm on MATH-held-out 500, both graders: greedy ≤ −3
and Tree30 ≥ −2. Convincing on MATH-ext 1704, both graders: greedy < 0 with one-sided McNemar p < 0.05 and Tree30 ≥ 0.
