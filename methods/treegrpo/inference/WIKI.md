# Streaming Tree-GRPO on HotpotQA with Wikipedia retrieval

This pilot measures scheduling with the [Search-R1 Qwen2.5-3B GRPO weights](https://huggingface.co/PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo).
It cannot establish the accuracy of a Tree-GRPO-trained checkpoint. The six-path
shape, search prompt, invalid-action feedback and retrieval conventions come from
[AMAP-ML/Tree-GRPO](https://github.com/AMAP-ML/Tree-GRPO/tree/19bf3fa0c74d8b9ba70619a09a2fd480c31b9d59)
(Apache 2.0). This standalone evaluator shares the repository's locked TreeRL
inference environment and adds the FAISS GPU wheel pinned in the Tree-GRPO lock.

## Procedures

Each question starts two trajectories. Each draws two independent fork sites
uniformly with replacement from the initial prompt and the nonterminal states
reached on that trajectory. Each state includes the observation or invalid-action
feedback. Three interaction turns are allowed, followed by one final generation
without retrieval. The original and both continuations count for each tree.

* Batch completes both initial trajectories and then starts four continuations.
  Each step waits for the entire generation batch and retrieval batch.
* Stream admits a continuation as soon as its first-choice state exists, including
  at the initial prompt. It overlaps pending searches with other active generations.
  A root ending early triggers any remaining continuations at its first eligible
  state in each independent random ordering. Restricting a uniform permutation to
  the eligible depths leaves a uniform order. No continuation is cancelled.

Both modes use the same per-question fork orders, per-path turn seeds and
temperature 1.0, with 500 tokens per action, 500 per observation and a rolling
4,096-token context. One A100 decodes. The second runs E5-base-v2 and exhaustively
searches all 21,015,324 Wikipedia vectors with FP16 FAISS FlatIP. The union of the
top three results per memory shard contains the global top three, up to tied scores.
Queries ready together are batched. There is no search-result cache.

The first 100 fullwiki validation questions are timed individually, rotating
which procedure goes first. Row 101 warms every mode. Each timed call clears
vLLM's prefix cache first, then includes templating, generation, retrieval and answer
extraction and voting. Grading and setup are excluded. Compare median seconds per question,
mean normalized exact match over six leaves (missing answers score zero), generated
tokens and search queries. Matched seeds do not ensure identical model outputs
under different batching. Per-question JSONL retains answers and fork depths.
The original six-path run at `db6abe7` did not vote. All suites use a single seed and no training.

## IID and Tree30 comparison

The comparison uses the staged pilot inputs offline and the same three-turn search budget.
Each question runs all four methods on the same pair of GPUs with 32 vLLM sequence slots.
Each method occupies each position in the order 25 times over 100 questions.

| Method | Independent roots | Draws per root | Continuations per draw | Answers |
| --- | ---: | ---: | ---: | ---: |
| IID6 | 6 | 0 | 0 | 6 |
| IID30 | 30 | 0 | 0 | 30 |
| Batch Tree30 | 6 | 2 | 2 | 30 |
| Streaming Tree30 | 6 | 2 | 2 | 30 |

IID starts all roots together and uses the same asynchronous retrieval and decoding as streaming.
The first six root seeds are common to all methods. Tree30 follows the project's six-root
layout and samples the two sites independently with replacement using the pilot's state rule.
Each site spawns two separately seeded paths. Both tree methods use the same fork orders.

For each question, maj@k scores the most frequent normalized answer. Missing answers abstain.
A seeded draw among sorted ties depends only on the question ID and seed. All missing scores zero.
Pass@k records whether any of the k answers matches. A tree's answers share history, so this is
observed coverage of that tree. Report both scores averaged over questions along with per-answer
exact match, mean generated tokens, mean search count and mean, median and p95 seconds per question.

## Fully online comparison

The `online` suite tests IID6, IID30, the previous fixed-width streaming Tree30
and fully online branching on the first 32 questions (subset) or 100 questions
(full). Both stages use row 101 for warmup. The full run includes the subset
questions again and measures all four methods using the same backend.
The prior streaming control keeps its late fallback. The online arm starts six
roots. On the initial prompt and after each search result or invalid-action
feedback, each root independently starts two children with probability 5/6.
The decision is seeded by question, root and depth. Children use independent
sampling seeds and inherit the remaining turn budget. They never fork. A root
answer ends its branch decisions immediately, with no backfill or cancellation.

The probability targets two draws per root at approximately 2.4 eligible states
per root, estimated from the previous comparison. The actual width varies from
6 to 54. Record min, mean and max width. Vote EM and any-answer EM use the
realized width for each question. They must not be interpreted as fixed maj@30
or pass@30. Both evaluations overlap the calibration questions.

All four methods have 64 sequence slots and the same vLLM 0.8.5 V0 optimization.
At each ReAct turn, identical prompts waiting together share one prefill.
The sampler forks KV blocks before the leader's first token and samples each
additional first token from the same logits with its own persistent generator.
Subsequent tokens use the normal decode queue. A batched mask excludes the
same out-of-vocabulary IDs as the earlier per-request filter. Different
observation prompts still need separate prefills. Compare times within this
suite because the earlier runs used a different backend.

Rows retain the parent index and depth of every fork. The evaluator replays
the online draws, verifies that no branch was deferred, checks first-token
sharing and accounts for every request as a prefill or a shared KV fork.
Engine steps, invalid actions and shared fork counts are logged separately.

## CIAI handoff

For the online subset, the two commands below check the staged inputs and
submit only a two-question smoke job (one hour) and its dependent 32-question
job (two hours). The receipt is `online-<commit-prefix>.jobs`.

```bash
bash methods/treegrpo/inference/launch-wiki.sh --check online
bash methods/treegrpo/inference/launch-wiki.sh --submit online
```

For the 100-question comparison, select `full` explicitly. This launches a
two-question smoke (one hour) and its dependent full run (six hours).
The receipt is `online100-<commit-prefix>.jobs`. The online suite defaults
to the subset when the third argument is omitted.

```bash
bash methods/treegrpo/inference/launch-wiki.sh --check online full
bash methods/treegrpo/inference/launch-wiki.sh --submit online full
```

### Earlier pilot and comparison

The orchestrator uses a clean detached checkout containing a mode-600 copy of
the cluster clone's `.env`. Run from its root. The first command checks the
snapshot and environment without submitting. The second submits both jobs.

```bash
bash methods/treegrpo/inference/launch-wiki.sh --check
bash methods/treegrpo/inference/launch-wiki.sh --submit
```

For the four-method comparison after the pilot, use this pair instead.

```bash
bash methods/treegrpo/inference/launch-wiki.sh --check comparison
bash methods/treegrpo/inference/launch-wiki.sh --submit comparison
```

The comparison's receipt is `tree30-<commit-prefix>.jobs`. Both stages verify the cached files
and reuse the unpacked corpus. Each output row includes all four methods in execution order.

The smoke job has three hours to install packages, verify the pinned files
in [inputs.json](inputs.json) and measure the first two questions in each mode.
Only the pilot downloads missing inputs and unpacks the corpus. The full job waits for smoke
success and has six hours. Both request two A100s, 16 CPUs and 160 GiB of RAM
on one node. Each has a separate W&B inference run. The pilot smoke stage needs
Hugging Face access, and both stages need W&B access. No server or open port
is needed. The FAISS index parts are read directly without a second joined copy.

Under `$OUTPUT_ROOT/treegrpo`, allow 98.32 GB for inputs and at least 11 GB of
extra working space. The pilot records IDs in `treegrpo-<commit-prefix>.jobs`.
Check that record and Slurm before any retry after a broken connection. The
full job reuses the smoke environment and rechecks the input files offline.
Each `wiki-<stage>-<job-id>` folder contains the input manifest, config, package
versions, `pairs.jsonl`, W&B files and final `summary.json`.

CPU checks from the repository root with the locked environment installed:

```bash
methods/treerl/.venv/bin/python -B -m unittest discover -s methods/treegrpo/inference -v
```
