# Tree-trained vs chain-trained policies under flat and tree deployment

Code, data, and per-checkpoint results for comparing two ways of training the same language model with reinforcement
learning on math problems, and two ways of deploying the result:

| | Flat deployment | Tree deployment |
| --- | --- | --- |
| **Chain training** (independent rollouts) | A | B |
| **Tree training** (EPTree rollouts, TreeRL) | C | D |

The question is whether a tree-trained checkpoint is worse than its chain-trained counterpart when it is deployed flat
(`C − A < 0`) while not being worse when it is deployed with tree search (`D − B ≥ 0`).

The training code is [TreeRL](https://github.com/THUDM/TreeRL) (built on OpenRLHF) with small changes; see `NOTICE`.

## Layout

```
training/    train.sh (one arm, one seed), ray_entry.py, train_reinforce_ray.py, slurm_seed.sbatch
inference/   evaluate_checkpoint.py (both deployment procedures), eval_run.sh, summarize.py
openrlhf/    RL library used by both (EPTree sampling, credit assignment, answer checking)
datasets/    train/minimal_1600.jsonl, eval/minimal_math500.jsonl, eval/confirmation_olympiad473.jsonl
configs/     local_reward.json (answers are graded locally, no reward server)
results/     per-checkpoint summaries and per-question correctness for the runs reported below
```

## Setup

Python 3.12, CUDA GPUs. `pip install -r requirements.txt`. Run every command from the repository root.
The base model is `Qwen/Qwen2.5-Math-1.5B-Instruct` (set `BASE_MODEL` to a local path to avoid downloading).

## Training

```bash
training/train.sh tree  44      # -> outputs/seed44_tree/ckpt/_actor_global_step{10,20,30,40,50}
training/train.sh chain 44      # -> outputs/seed44_chain/ckpt/...
```

Both arms share: 16 prompts per update from `datasets/train/minimal_1600.jsonl`, 50 updates, learning rate 1.5e-6
(constant), weight decay 0.1, no KL term, temperature 1.2, top-p 0.95, prompt cap 1024 tokens, full-response cap 1024
tokens, bf16, DeepSpeed ZeRO-2, a checkpoint every 10 updates.

| | Rollouts per prompt | Samples per update | Credit |
| --- | --- | --- | --- |
| `tree` | EPTree M=6, N=2, L=1, T=2: 30 responses that share prefixes | 480 | state value from descendant outcomes, sqrt weighting |
| `chain` | 16 independent responses | 256 | reward minus leave-one-out mean |

The arms are matched on prompts and updates, not on generated tokens.

`LAYOUT=6gpu` (default) uses 2 GPUs for the trained model, 2 for the frozen reference copy and 2 vLLM engines for
rollouts; `LAYOUT=4gpu` uses 2 + 1 + 1. `GPUS` selects the devices. A 50-update run takes about 1 h (chain) or 2–2.5 h
(tree) on H200 GPUs. `training/slurm_seed.sbatch <seed>` runs both arms and their evaluation on one 8-GPU node.

## Inference and evaluation

`inference/evaluate_checkpoint.py` runs both deployment procedures on every question and grades them by symbolic
answer equivalence:

- **Flat**: one greedy (temperature 0) response, at most 1024 tokens.
- **Tree**: EPTree with the training shape (M=6, N=2, L=1, T=2; 30 responses, temperature 1.2, top-p 0.95, path cap
  1024 tokens), then a majority vote over the 30 extracted answers. The gold answer is read only after the vote.

```bash
inference/eval_run.sh tree  outputs/seed44_tree      # all checkpoints of a run, MATH500
inference/eval_run.sh chain outputs/seed44_chain
python inference/summarize.py outputs                # C−A and D−B per seed and update

# a single checkpoint, or another question set
python inference/evaluate_checkpoint.py --model outputs/seed44_tree/ckpt/_actor_global_step40 \
    --method tree --step 40 --data datasets/eval/confirmation_olympiad473.jsonl --output-dir outputs/seed44_tree/eval_confirm
```

Each evaluation writes `summary.json` (accuracies, token counts, cap-hit rates) and `predictions.jsonl` (every flat
response and every tree vote). `--method` only labels the output directory with the training arm.

## Results so far

Qwen2.5-Math-1.5B-Instruct, four training seeds, all 500 MATH500 questions, one evaluation seed. Entries are numbers of
correct answers; `C−A` and `D−B` are tree-trained minus chain-trained. `python inference/summarize.py` reproduces the
table from `results/math500/`.

```
seed step |  tree-trained   | chain-trained   |  C-A  D-B   (n)
          | greedy treevote | greedy treevote |
  42   10 |    358      378 |    355      381 |   +3   -3   (500)
  42   20 |    355      379 |    352      375 |   +3   +4   (500)
  42   30 |    353      373 |    354      382 |   -1   -9   (500)
  42   40 |    355      373 |    350      376 |   +5   -3   (500)
  42   50 |    355      377 |    359      381 |   -4   -4   (500)
  42 mean C-A: +1.2 questions = +0.24 pp

  43   10 |    354      368 |    354      371 |   +0   -3   (500)
  43   20 |    356      372 |    351      376 |   +5   -4   (500)
  43   30 |    351      384 |    353      373 |   -2  +11   (500)
  43   40 |    352      378 |    356      379 |   -4   -1   (500)
  43   50 |    354      379 |    358      388 |   -4   -9   (500)
  43 mean C-A: -1.0 questions = -0.20 pp

  44   10 |    349      367 |    351      379 |   -2  -12   (500)
  44   20 |    359      378 |    354      372 |   +5   +6   (500)
  44   30 |    354      378 |    356      379 |   -2   -1   (500)
  44   40 |    352      389 |    360      379 |   -8  +10   (500)
  44   50 |    357      379 |    359      374 |   -2   +5   (500)
  44 mean C-A: -1.8 questions = -0.36 pp

  45   20 |    358      374 |    351      377 |   +7   -3   (500)
  45   30 |    354      375 |    355      377 |   -1   -2   (500)
  45   40 |    354      376 |    357      384 |   -3   -8   (500)
  45   50 |    351      386 |    357      377 |   -6   +9   (500)
  45 mean C-A: -0.8 questions = -0.15 pp
```

How to read this:

- Averaged over the 19 seed/update pairs, the greedy difference `C−A` is −0.6 questions (−0.12 pp). These runs do not
  show a systematic greedy deficit of tree training.
- Individual pairs vary by several questions in both directions. Two pairs have the pattern of interest, tree-trained
  worse under greedy and better under tree voting: seed 44 update 40 (−8 / +10) and seed 45 update 50 (−6 / +9).
  They were picked out of 19 pairs after looking at the results, so both were re-evaluated on
  `datasets/eval/confirmation_olympiad473.jsonl` with a rule fixed beforehand (greedy difference ≤ −3, tree-vote
  difference ≥ −2). Seed 45 update 50 passes (greedy 179 vs 182, tree vote 212 vs 206); seed 44 update 40 fails
  (175 vs 180, 205 vs 209). Neither greedy gap is statistically significant.
- Known grading issue: `openrlhf/utils/math_verifier.equivalent` parses answers without LaTeX delimiters, which
  mis-grades some answers in both directions (for example `6\sqrt{2}` counts as equal to `6`) and can merge different
  answers when tree votes are clustered. The numbers above use it as is; a corrected grader changes individual
  pair differences by up to four questions.
- Seed 45 was trained with `LAYOUT=4gpu`, the others with `LAYOUT=6gpu`. The update-10 chain checkpoint of seed 45 was
  lost, so that row is missing.
- `results/math500/per_question_correct.json` has `[flat_correct, tree_correct]` for every question and checkpoint.

### Ranking reversals along one training run

The paper's own example compares two checkpoints of the same tree-trained run (the later one worse under greedy,
better under tree voting). Every within-run pair of that kind found on MATH500 (greedy gap ≥ 5, opposite vote gap ≥ 3)
was re-evaluated on olympiad473 with a rule fixed beforehand: later minus earlier greedy ≤ −3 and tree vote ≥ −2,
required under both the stored grader and a corrected grader. Five of fourteen passed (greedy / tree vote):

| Run | Updates | MATH500 | olympiad473 |
| --- | --- | --- | --- |
| seed 44, tree-trained | 20 → 40 | −7 / +11 | −10 / +8 |
| seed 45, tree-trained | 20 → 50 | −7 / +12 | −3 / +10 |
| seed 45, tree-trained | 30 → 50 | −3 / +11 | −6 / +14 |
| seed 45, tree-trained | base → 50 | −5 / +10 | −5 / +13 |
| seed 46, chain-trained | 10 → 30 | −5 / +8 | −3 / +5 |

The three seed-45 pairs share the update-50 checkpoint. With no real differences, about 2–3 of the 14 would pass by
chance, so five is suggestive but not significant. Olympiad473 summaries are in `results/olympiad473/`.

## Checkpoints

The checkpoints named above are on Hugging Face: https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b
(`seed44/{tree_step20,tree_step40,chain_step40}`, `seed45/{tree_step20,tree_step30,tree_step50,chain_step50}`,
`seed46/{chain_step10,chain_step30}`). Pass a downloaded folder to
`--model` of `inference/evaluate_checkpoint.py`.

## License

Apache License 2.0, inherited from TreeRL and OpenRLHF. See `LICENSE` and `NOTICE`.
