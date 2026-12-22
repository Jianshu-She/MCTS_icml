# Upstream: TreeRL

- Source: https://github.com/THUDM/TreeRL (Apache License 2.0, see `../../LICENSE` and `../../NOTICE`),
  itself based on OpenRLHF.
- Closest commit: `63ea99e` (2025-06-16). Of the 45 `openrlhf/` files outside `models/` that both trees have,
  34 are identical to TreeRL's release commits (`3feada6` to `63ea99e`) and 11 differ.

## What differs from upstream

- `openrlhf/models/` was missing from this repository: the original `.gitignore` line `models/` matched it, so it was
  never committed. It was restored from TreeRL `63ea99e`. The only change is the `HfDeepSpeedConfig` import in
  `actor.py` and `model.py`, which moved from `transformers.deepspeed` to `transformers.integrations.deepspeed`
  (`transformers.deepspeed` does not exist in transformers 4.51.1). Whether the authors' own copy differed in other
  ways is unknown.
- Local changes by this repository's authors (`NOTICE`): `--stop_after_updates`, length-cap statistics for tree
  rollouts, a local reward (`openrlhf/utils/math_verifier.py`, `configs/local_reward.json`). They account for the 11
  differing files:
  `trainer/ppo_utils/{entropy_chain_local_manager,evaluation,experience_maker,parallel_mcts,tree_node}.py`,
  `trainer/ray/{reinforce_actor,vllm_engine}.py`, `trainer/reinforce_trainer.py`,
  `utils/{deepspeed,distributed_util,utils}.py`, and `training/train_reinforce_ray.py`.
- With `SAVE_BRANCH_TRACES=1`, the 1.5B tree launcher passes `--branch_trace_dir` to the trainer.
  Each actor appends one record per prompt to `<run>/calibration/rank-<rank>.jsonl`.
  `policy_step` counts optimizer updates completed before sampling. For example, step 49
  produced the rollouts used for update 50. Each root stores the sampled token's natural
  log probability at every position and a mask where true excludes a split. Each node
  records its parent, zero-based split, continuation length, binary reward and finish reason.
  Check for repeated steps if resuming in the same output directory.
- `inference/`, `training/train-1.5b.sh`, `training/ray_entry.py`, `training/sync_outputs.sh`,
  `training/tree-vs-chain-1.5b.sbatch` (formerly `slurm_seed.sbatch`), `qwen7b/` and `configs/` are this repository's own. TreeRL's release has a single launch
  script, `scripts/treerl-qw14b.sh` (`ray job submit` for its 14B setup).

The copied code (`openrlhf/`, `training/train_reinforce_ray.py`) is excluded from ruff formatting so that it stays
comparable with upstream and `qwen7b/patches/treerl_7b.patch` keeps applying.
