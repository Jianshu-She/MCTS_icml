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

The first 100 fullwiki validation questions are timed individually, alternating
which procedure goes first. Row 101 warms both modes. Each timed call clears
vLLM's prefix cache first, then includes templating, generation, retrieval and answer
extraction. Grading and setup are excluded. Compare median seconds per question,
mean normalized exact match over six leaves (missing answers score zero), generated
tokens and search queries. Matched seeds do not ensure identical model outputs
under different batching. Per-question JSONL retains answers and fork depths.
This is a single-seed pilot, with no training and no majority vote.

## CIAI handoff

The orchestrator uses a clean detached checkout containing a mode-600 copy of
the cluster clone's `.env`. Run from its root. The first command checks the
snapshot and environment without submitting. The second submits both jobs.

```bash
bash methods/treegrpo/inference/launch-wiki.sh --check
bash methods/treegrpo/inference/launch-wiki.sh --submit
```

The smoke job has three hours to install the cached packages, download and
verify the pinned files in [inputs.json](inputs.json), unpack the corpus and
measure the first two questions in both modes. The full job waits for smoke
success and has six hours. Both request two A100s, 16 CPUs and 160 GiB of RAM
on one node. Each has a separate W&B inference run. The smoke stage needs
Hugging Face access, and both stages need W&B access. No server or open port
is needed. The FAISS index parts are read directly without a second joined copy.

Under `$OUTPUT_ROOT/treegrpo`, allow 98.32 GB for inputs and at least 11 GB of
extra working space. The launcher records IDs in `treegrpo-<commit-prefix>.jobs`.
Check that record and Slurm before any retry after a broken connection. The
full job reuses the smoke environment and rechecks the input files offline.
Each `wiki-<stage>-<job-id>` folder contains the input manifest, config, package
versions, `pairs.jsonl`, W&B files and final `summary.json`.

CPU checks from the repository root with the locked environment installed:

```bash
methods/treerl/.venv/bin/python -B -m unittest discover -s methods/treegrpo/inference -v
```
