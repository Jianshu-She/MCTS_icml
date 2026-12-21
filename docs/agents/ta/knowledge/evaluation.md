# Methods and evaluation procedures

[TreeRL](#treerl) · [TreePO](#treepo) · [Tree-GRPO](#tree-grpo) · [Datasets](#datasets) · [Results and job IDs](results.md)

Each method uses its own copy of the training framework. Paths within each method section are relative
to that method's directory. See the [repository layout](../../../../README.md#layout) for the launchers.

## TreeRL

The [OpenRLHF package](../../../../methods/treerl/openrlhf/) and
[training entry point](../../../../methods/treerl/training/train_reinforce_ray.py) derive from
[THUDM/TreeRL](https://github.com/THUDM/TreeRL), which builds on
[OpenRLHF](https://github.com/OpenRLHF/OpenRLHF). Both projects use the [Apache 2.0 license](../../../../LICENSE).
The closest known TreeRL revision is `63ea99e` (2025-06-16). Of the 45 shared `openrlhf/` files outside
`models/`, 34 match TreeRL's release commits (`3feada6` to `63ea99e`) and 11 differ.

- **README reproduction** — `inference/evaluate_checkpoint.py:456` evaluates each checkpoint with greedy decoding and Tree30. Tree30 uses six roots, two split positions per root and two branches per split. See the [run record](../work/readme-1.5b.md).
- **Voting** — `inference/evaluate_checkpoint.py:78` groups equivalent answers and uses mean log probability to break ties. `openrlhf/utils/math_verifier.py:94` checks equivalence.
- **Latency** — `inference/latency.py:194` selects the procedure. Tree6 uses two roots with two extra branches per root. IID6 draws six independent samples. The [protocol](../../../../methods/treerl/inference/LATENCY.md) describes timing and hardware.
- **Metrics** — `inference/latency_report.py:12` divides correct on-time answers by all questions. The optional bootstrap at `inference/latency_report.py:24` resamples six answers with replacement. Deadline scores use the original vote.

### Local changes to TreeRL

- `openrlhf/models/` was missing because the original `.gitignore` line `models/` matched it, so it was
  never committed. It was restored from TreeRL `63ea99e`. The only change is the `HfDeepSpeedConfig` import in
  `actor.py` and `model.py`, which moved from `transformers.deepspeed` to `transformers.integrations.deepspeed`
  (`transformers.deepspeed` does not exist in transformers 4.51.1). Whether the authors' own copy differed in other
  ways is unknown.
- The repository's authors added `--stop_after_updates`, length-cap statistics for tree
  rollouts and a local reward (`openrlhf/utils/math_verifier.py`, `configs/local_reward.json`). The 11 changed files under
  `openrlhf/` are
  `trainer/ppo_utils/{entropy_chain_local_manager,evaluation,experience_maker,parallel_mcts,tree_node}.py`,
  `trainer/ray/{reinforce_actor,vllm_engine}.py`, `trainer/reinforce_trainer.py`,
  and `utils/{deepspeed,distributed_util,utils}.py`. The authors also changed `training/train_reinforce_ray.py`.
- `inference/`, `training/train-1.5b.sh`, `training/ray_entry.py`, `training/sync_outputs.sh`,
  `training/tree-vs-chain-1.5b.sbatch` (formerly `slurm_seed.sbatch`), `qwen7b/` and `configs/` are this repository's own. TreeRL's release has a single launch
  script, `scripts/treerl-qw14b.sh` (`ray job submit` for its 14B setup).

The copied code (`openrlhf/`, `training/train_reinforce_ray.py`) is excluded from Ruff formatting so that it stays
comparable with upstream and `qwen7b/patches/treerl_7b.patch` keeps applying.

## TreePO

[TreePO and DAPO](../../../../methods/treepo/README.md) use the verl fork (0.3.1.dev) from
[multimodal-art-projection/TreePO at f0555239](https://github.com/multimodal-art-projection/TreePO/tree/f05552394e734ea2838cf9e3b8191f5093319dcf),
the upstream revision checked on 2026-12-21. See the [license](../../../../methods/treepo/LICENSE)
and [copyright notice](../../../../methods/treepo/Notice.txt).

- The only change inside `verl/` or `recipe/` is in
  [vllm_rollout_spmd.py](../../../../methods/treepo/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py#L202).
  It accepts an explicit `engine_seed` for the vLLM engine. The original `seed` key is also forwarded to each
  SamplingParams instance, which risks identical draws on repeated prompts. The default behavior is unchanged
  when `engine_seed` is absent.
- The [training launcher](../../../../methods/treepo/training/train-7b.sh) adapts
  [the upstream recipe](https://github.com/multimodal-art-projection/TreePO/blob/f05552394e734ea2838cf9e3b8191f5093319dcf/recipe/treepo/run_treepo_train.sh).
  It names runs by seed and arm, exports Hugging Face checkpoints alongside sharded states, saves every
  20 updates by default, and uses a single local Ray node. The DAPO arm uses the same trainer with independent
  rollouts and the upstream DAPO GRPO advantage estimator.
- [Tree parameters](../../../../methods/treepo/configs/rollout.sh) follow the worker's effective settings, including two initial branches.
  The upstream launcher sets the random first split and repetition options in fields the worker does not read.
  It also passes a fallback window of −1, which can produce a nonpositive random range in
  [the fallback function](../../../../methods/treepo/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py#L432). Both launchers omit
  this override so the worker uses its default window of one 512-token segment.
- [Offline evaluation](../../../../methods/treepo/inference/eval-7b.sh) uses the upstream generation entry point and a separate CPU
  [scorer](../../../../methods/treepo/inference/score.py). It calls the same math checker and bootstrap reducers as `main_eval.py`
  and supports greedy and single-GPU runs without upstream's eight-GPU timing assertions. The local
  [converter](../../../../methods/treepo/inference/prepare_math.py) applies the TreePO math instruction to the repository's evaluation JSONL.

<details>
<summary>Reproduce the TreePO file selection</summary>

Run this command in the upstream TreePO clone to list the files selected for import.

```bash
git ls-tree -r --name-only f05552394e734ea2838cf9e3b8191f5093319dcf -- \
  LICENSE Notice.txt verl recipe/treepo/__init__.py recipe/treepo/vllm_rollout_tree.py \
  recipe/dapo/config/dapo_trainer.yaml recipe/dapo/dapo_ray_trainer.py recipe/dapo/main_dapo.py \
  ':(exclude)verl/trainer/runtime_env.yaml'
```

The import used `git archive` on those paths. The excluded Ray environment contains machine-specific paths
and a hardcoded credential. The launchers use a local Ray instance and environment variables. Upstream examples,
datasets, unrelated recipes, installers and cluster launchers are omitted.

</details>

## Tree-GRPO

[Multi-hop QA](../../../../methods/treegrpo/README.md) uses the verl and Search-R1 forks from
[AMAP-ML/Tree-GRPO at 19bf3fa0](https://github.com/AMAP-ML/Tree-GRPO/tree/19bf3fa0c74d8b9ba70619a09a2fd480c31b9d59),
released under [Apache 2.0](../../../../methods/treegrpo/LICENSE).

`training/train-3b.sh` translates the upstream `train_multihopqa_tree_search.sh` and `train_multihopqa_grpo.sh`
settings into single-node launch commands using the local Ray runtime. It replaces fixed paths and SwanLab with
the shared output and optional W&B settings. The upstream tree script passes an undefined `$lr`. This wrapper uses
the checked-in `ppo_trainer.yaml` default of 1e-6 unless `LR` is specified.

`inference/validate.py` runs the upstream multi-turn validation loop with rollout-only workers. It sets greedy
decoding in the worker configuration because the agent loop reconstructs active batches during retrieval.
The upstream training, branching, reward, and optimizer update rules remain in the imported packages.

- `verl/workers/fsdp_workers.py` skips optimizer creation when a rollout-only worker supplies no optimizer
  configuration. The training worker still constructs its optimizer.
- `scripts/merge_ckpt/model_merger.py` reads the FSDP export's `huggingface/` subdirectory and saves only the
  tokenizer for text models. This fork provides no `hf_processor` helper.
- Both `scripts/data_process/qa_search_*_merge.py` take the FlashRAG source through `--dataset`. Evaluation
  requires a test or dev split. The upstream fallback to train and the hardcoded StrategyQA path are disabled.
- `search_r1/search/retrieval_server.py` requires explicit corpus and index paths and binds to localhost.

<details>
<summary>Reproduce the Tree-GRPO file selection</summary>

Run this command in the upstream Tree-GRPO clone. Extract the archive into an empty directory to compare it
with the corresponding local paths.

```bash
git archive 19bf3fa0c74d8b9ba70619a09a2fd480c31b9d59 \
  LICENSE verl search_r1/__init__.py search_r1/llm_agent search_r1/search/retrieval_server.py \
  scripts/download.py scripts/data_process/qa_search_train_merge.py scripts/data_process/qa_search_test_merge.py \
  scripts/merge_ckpt/model_merger.py ':!**/__pycache__/*' ':!**/.DS_Store' ':!verl/utils/tracking.bkp.py' \
  ':!verl/trainer/runtime_env*.yaml' ':!verl/trainer/config/ppo_trainer_test.yaml'
```

</details>

## Datasets

The [released 1.5B checkpoints](../../../../README.md#released-mismatch-checkpoints) use these splits.

| Purpose | Repository file | Source |
| --- | --- | --- |
| Training | [minimal_1600.jsonl](../../../../datasets/train/minimal_1600.jsonl) | Fixed subset of 1,600 problems from the TreeRL training pool |
| Screening | [minimal_math500.jsonl](../../../../datasets/eval/minimal_math500.jsonl) | MATH500 |
| Confirmation | [confirmation_olympiad473.jsonl](../../../../datasets/eval/confirmation_olympiad473.jsonl) | 473 problems from OlympiadBench |

### MATH-4.5K

Local file `datasets/eval/minimal_math4500.jsonl` comes from the
[pinned MATH test split](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval/blob/0530c78699ea5e8eb5530600900e1f328b48acad/data/test-00000-of-00001.parquet).
Exclude all 500 exact MATH500 question matches from 5,000 distinct problems, keeping source order.
Use the last balanced boxed answer from each solution (verified against all 500 validation labels).
IDs use `math-test/sha256/` plus the hash of the UTF-8 question. Local source and one-based overlap
line numbers are in `outputs/math4500/test.parquet` and `outputs/math4500/overlap.tsv`.
The split has 123 exact matches to the local training file. See the [backlog](../TODO.md).
