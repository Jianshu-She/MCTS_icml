---
status: planned
parent:
depends-on: [layout-uv]
updated: 2026-12-22
---

# A100 handoff for TreeRL 1.5B

Reproduce [H200 job 25210](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree-3839171120)
on the other cluster. Start from Qwen2.5-Math-1.5B-Instruct, seed 45, and train the
tree arm for **100 updates**. Keep the two actor GPUs, one reference GPU and one
vLLM engine. Use the same 1,600 prompts, 16 prompts per update, 30 trajectories
per prompt, BF16 and vLLM V0. The H200 run took 5 h 11 min and used about 250 GB
for checkpoints, traces and the final export. A100 memory fit and runtime are unknown.

## Next steps

The older three-update pilot in `layout-uv.md` is a separate proposal.

1. Check out `ta-dev`. From the repository root run `uv sync --project methods/treerl --locked`.
   Load the cluster's CUDA toolkit with `CUDA_HOME` set, log into W&B and set
   `OUTPUT_ROOT` to durable storage. Stage [the original base model](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct/tree/aafeb0fc6f22cbf0eaeed126eff8be45b0360a35)
   at `models/Qwen2.5-Math-1.5B-Instruct`.
2. Confirm the target cluster's resources and exact submission with the user.
   Use one node with four A100s in a single allocation. The H200 job requested
   48 CPUs and 300 GB host RAM. Run the following from the repository root.

```bash
set -euo pipefail
out="${OUTPUT_ROOT:?}/treerl/seed45_tree_a100_${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD > "$out/commit"
git diff HEAD -- methods/treerl scripts datasets/train > "$out/run.diff"
export BASE_MODEL="$PWD/models/Qwen2.5-Math-1.5B-Instruct"
export WANDB_ENTITY=timur-aisin-mbzuai WANDB_PROJECT=mcts-icml WANDB_DIR="$out"
export WANDB_MODE=online WANDB_GROUP='' WANDB_RUN_GROUP='' HF_BUCKET=''
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 SAVE_OPTIMIZER=1 SAVE_BRANCH_TRACES=1
export LAYOUT=4gpu GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" UPDATES=100
uv run --locked --project methods/treerl methods/treerl/training/train-1.5b.sh tree 45 "$out"
```

Check for 100 optimizer updates, ten model and optimizer checkpoint pairs,
the final export and 800 trace records per actor. Keep optimizer state local.
Follow the [W&B rules](../knowledge/results.md#wb-checkpoint-logging) for the
detected A100 model. Use a fresh training run. When comparing checkpoints, save
the inference layout as `TreeRL-A100`.

## History

2026-12-22 — The user requested this handoff and the W&B changes. The H200 run
used `4929f22` plus the saved diff in `outputs/treerl/seed45_tree/provenance/`.
The training input was `datasets/train/minimal_1600.jsonl`. No A100 job submitted.
