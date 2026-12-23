#!/usr/bin/env bash
# Train one arm of the tree-vs-chain comparison.
#   training/train-1.5b.sh <tree|chain> <seed> [output_dir]
# Environment:
#   BASE_MODEL  path or HF id of the starting model (default Qwen/Qwen2.5-Math-1.5B-Instruct)
#   GPUS        comma-separated GPU ids (default 0,1,2,3,4,5)
#   LAYOUT      6gpu (2 actor ranks, 2 reference ranks, 2 vLLM engines; default)
#               4gpu (2 actor ranks, 1 reference rank, 1 vLLM engine)
#   UPDATES     optimizer updates before stopping (default 50)
#   SAVE_STEPS  checkpoint interval in optimizer updates (default 10)
#   SAVE_OPTIMIZER=1   also save local DeepSpeed state at checkpoints and at the last update
#   SAVE_BRANCH_TRACES=1   record root token scores and branch outcomes for offline calibration
# Also read from <repo>/.env (see .env.example); variables already set win:
#   OUTPUT_ROOT    outputs go to $OUTPUT_ROOT/treerl/seed<seed>_<arm> (default: outputs/ in this folder)
#   WANDB_PROJECT  log training curves to wandb (off when unset); WANDB_ENTITY, WANDB_GROUP (default model-method-GPU)
#   HF_BUCKET      mirror the output folder to $HF_BUCKET/treerl/<run> during and after training (off when unset)
# The two arms share every setting except how rollouts are generated and credited:
#   tree  : EPTree M=6 N=2 L=1 T=2, 30 responses per prompt, state-value credit (480 samples per update)
#   chain : 16 independent responses per prompt, leave-one-out baseline (256 samples per update)
set -euo pipefail

METHOD=$1
SEED=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd)

# shellcheck source=../../../scripts/load-env.sh
source "$ROOT/../../scripts/load-env.sh"

if [ -n "${OUTPUT_ROOT:-}" ]; then
  OUTDIR=$OUTPUT_ROOT/treerl
else
  OUTDIR=$ROOT/outputs
fi

OUT=${3:-$OUTDIR/seed${SEED}_${METHOD}}
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen2.5-Math-1.5B-Instruct}
GPUS=${GPUS:-0,1,2,3,4,5}
LAYOUT=${LAYOUT:-6gpu}
UPDATES=${UPDATES:-50}

if [ "$LAYOUT" = 4gpu ]; then
  REF=1
  ENGINES=1
  export NUM_GPUS=4
else
  REF=2
  ENGINES=2
  export NUM_GPUS=6
fi

if [ "$METHOD" = tree ]; then
  EXTRA=(
    --train_batch_size 480
    --num_trace_per_sample 30
    --use_mcts
    --use_entropy_tree
    --process_supervision
    --use_state_value_reward
    --use_pure_binary
    --use_weighted_value
    --weighted_value_style sqrt
    --use_all_terminals
    --correct_bonus_threshold 0
    --m 6
    --n 2
    --l 1
    --t 2
    --binary_judge_url local
    --extractor_url local
    --reward_model_url local
  )
elif [ "$METHOD" = chain ]; then
  EXTRA=(
    --train_batch_size 256
    --num_trace_per_sample 16
  )
else
  echo "method must be tree or chain" >&2
  exit 2
fi

# The comma in --prompt_data is OpenRLHF's path,weight syntax, not an array separator.
# shellcheck disable=SC2054
ARGS=(
  # Placement: actor, reference model and vLLM engines
  --ref_num_nodes 1
  --ref_num_gpus_per_node "$REF"
  --reward_num_nodes 0
  --reward_num_gpus_per_node 1
  --actor_num_nodes 1
  --actor_num_gpus_per_node 2
  --vllm_num_engines "$ENGINES"
  --vllm_tensor_parallel_size 1

  # Model and output
  --pretrain "$BASE_MODEL"
  --reward_pretrain "$BASE_MODEL"
  --save_path "$OUT/final"
  --ckpt_path "$OUT/ckpt"

  # Batching: 16 prompts per update
  --micro_train_batch_size 1
  --micro_rollout_batch_size 1
  --generation_batch_size 32
  --inference_batch_size 1
  --rollout_batch_size 16
  --num_episodes 1
  --max_epochs 1
  --max_samples 1600
  --prompt_max_len 1024
  --generate_max_len 1024

  # Optimization
  --zero_stage 2
  --bf16
  --actor_init_on_gpu
  --actor_learning_rate 1.5e-6
  --lr_scheduler_type cosine
  --min_actor_learning_rate_lr 1
  --l2 0.1
  --init_kl_coef 0

  # Sampling
  --top_p 0.95
  --temperature 1.2

  # Data and reward
  --prompt_data datasets/train/minimal_1600.jsonl,1
  --input_key text
  --label_key label
  --source_key data_type
  --remote_rm_url configs/local_reward.json
  --normalize_reward
  --normalize_reward_from_multi_traces_with_rloo
  --mask_repeated_samples

  # Memory
  --gradient_checkpointing
  --gradient_checkpointing_use_reentrant

  # Task, checkpoints and run length
  --task_type qwen-math-reinforce
  --training_type math
  --save_steps "${SAVE_STEPS:-10}"
  --stop_after_updates "$UPDATES"
  --seed "$SEED"
)

if [ "${SAVE_OPTIMIZER:-0}" = 1 ]; then
  ARGS+=(--save_ckpt)
fi
if [ "${SAVE_BRANCH_TRACES:-0}" = 1 ] && [ "$METHOD" = tree ]; then
  ARGS+=(--branch_trace_dir "$OUT/calibration")
fi

# wandb: one run per output folder; the fixed id lets a restarted job keep logging to the same run.
WANDB=()
if [ -n "${WANDB_PROJECT:-}" ]; then
  RUN_NAME=$(basename "$OUT")
  WANDB=(
    --use_wandb true
    --wandb_project "$WANDB_PROJECT"
    --wandb_run_name "training-${RUN_NAME#training-}"
    --wandb_id "$RUN_NAME-$(printf %s "$OUT" | cksum | cut -d' ' -f1)"
  )
  if [ -n "${WANDB_GROUP:-${WANDB_RUN_GROUP:-}}" ]; then
    WANDB+=(--wandb_group "${WANDB_GROUP:-$WANDB_RUN_GROUP}")
  fi
  if [ -n "${WANDB_ENTITY:-}" ]; then
    WANDB+=(--wandb_org "$WANDB_ENTITY")
  fi
fi

mkdir -p "$OUT"
cd "$ROOT"

# Mirror the run to the Hugging Face bucket every 10 minutes, and once more when this script exits (also on failure).
if [ -n "${HF_BUCKET:-}" ]; then
  SYNC_DEST=${HF_BUCKET%/}/treerl/$(basename "$OUT")
  "$ROOT/training/sync_outputs.sh" "$OUT" "$SYNC_DEST" --watch &
  SYNC_PID=$!
  final_sync() {
    local status=$?
    set +e
    # The watcher finishes an upload in progress before it exits.
    kill "$SYNC_PID" 2>/dev/null
    wait "$SYNC_PID" 2>/dev/null
    "$ROOT/training/sync_outputs.sh" "$OUT" "$SYNC_DEST"
    exit "$status"
  }
  trap final_sync EXIT
fi
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
export VLLM_USE_V1=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset RAY_ADDRESS

CUDA_VISIBLE_DEVICES=$GPUS python -u training/ray_entry.py "${ARGS[@]}" "${EXTRA[@]}" "${WANDB[@]}" 2>&1 \
  | tee "$OUT/training.log"
