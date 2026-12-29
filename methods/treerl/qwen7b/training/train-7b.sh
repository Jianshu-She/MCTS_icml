#!/usr/bin/env bash
# Train one arm of the 7B one-to-one comparison on 4 GPUs (actor + reference colocated on 2 GPUs, 2 vLLM engines).
#   qwen7b/training/train-7b.sh <m7i|m7i-8k|r1-8k|q14-8k|m7p|lr5> <tree|chain> <seed> [output_dir]
# Run qwen7b/setup_code.sh once first. Environment:
#   BASE_MODEL  Qwen2.5-7B-Instruct with the Qwen2.5-Math system prompt (build it with build_mathsys_view.py)
#   GPUS        4 GPU ids (default 0,1,2,3)
#   SAVE_DS=1   also keep the newest DeepSpeed optimizer state (needed to resume a preempted run via
#               RESUME_STEP/RESUME_DIR)
# Variants (everything else is shared; checkpoints every 10 updates):
#   m7i : T 1.2, top-p 0.95, min-p 0.05, capped-path credit 0,  LR 1.5e-6,  60 updates
#   m7i-8k : m7i with 8192 response tokens and an explicit schedule (see H200.md)
#   r1-8k : DeepSeek-R1-Distill-Qwen-7B, native template, no min-p filter, KL 1e-4
#   q14-8k : Qwen2.5-14B-Instruct timing proxy only, CPU Adam offload
#   m7p : T 1.2, top-p 0.95, min-p 0,    capped-path credit -1, LR 1.5e-6,  60 updates
#   lr5 : T 1.2, top-p 0.95, min-p 0,    capped-path credit -1, LR 5e-6,   100 updates
# Arms: tree = EPTree M6/N2/L1/T2, 30 paths per prompt, state-value credit (480 samples per update);
#       chain = 16 independent responses per prompt, leave-one-out baseline (256 samples per update).
set -euo pipefail

VARIANT=$1
METHOD=$2
SEED=$3
Q=$(cd "$(dirname "$0")/.." && pwd)
OUT=${4:-$Q/outputs/$VARIANT/seed${SEED}_${METHOD}}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
: "${BASE_MODEL:?set BASE_MODEL to the staged model directory}"
GPUS=${GPUS:-0,1,2,3}
BUILD=${TREERL_7B_BUILD:-$Q/build}
RESPONSE=2048
EPISODES=1
SAVE_STEPS=10
KL=0
if [[ $VARIANT == *-8k && $METHOD != tree ]]; then
  echo "The 8K H200 recipe is tree-only" >&2
  exit 2
fi

case $VARIANT in
  m7i | m7i-8k | r1-8k | q14-8k)
    MINP=0.05
    INVALID=0
    LR=1.5e-6
    UPDATES=60
    if [[ $VARIANT == r1-8k || $VARIANT == q14-8k ]]; then
      MINP=0
      KL=1e-4
    fi
    if [[ $VARIANT == *-8k ]]; then
      RESPONSE=8192
      case ${H200_UPDATES:?Run through the H200 launcher} in
        100) EPISODES=1 ;;
        340) EPISODES=4 ;;
        *) echo "Unsupported H200 schedule" >&2; exit 2 ;;
      esac
      UPDATES=$H200_UPDATES
      if [[ ${TREERL_PILOT:-0} == 1 ]]; then
        UPDATES=3
        SAVE_STEPS=3
      elif [[ ${TREERL_SMOKE:-0} == 1 ]]; then
        UPDATES=2
        SAVE_STEPS=2
      fi
      run_name=${OUT##*/}
      LOGGING=(
        --branch_trace_dir "$OUT/calibration"
        --use_wandb true --wandb_project "${WANDB_PROJECT:?}"
        --wandb_group "${WANDB_GROUP:?}" --wandb_run_name "training-$run_name"
        --wandb_id "$run_name"
      )
      if [[ -n ${WANDB_ENTITY:-} ]]; then
        LOGGING+=(--wandb_org "$WANDB_ENTITY")
      fi
    fi
    ;;
  m7p)
    MINP=0.0
    INVALID=-1
    LR=1.5e-6
    UPDATES=60
    ;;
  lr5)
    MINP=0.0
    INVALID=-1
    LR=5e-6
    UPDATES=100
    ;;
  *)
    echo "variant must be m7i, m7i-8k, r1-8k, q14-8k, m7p or lr5" >&2
    exit 2
    ;;
esac

case $METHOD in
  tree)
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
    ;;
  chain)
    EXTRA=(
      --train_batch_size 256
      --num_trace_per_sample 16
    )
    ;;
  *)
    echo "method must be tree or chain" >&2
    exit 2
    ;;
esac

DSF=(--save_steps "$SAVE_STEPS")
if [ "${SAVE_DS:-0}" = 1 ]; then
  DSF+=(
    --save_ckpt
    --max_ckpt_num 1
    --max_ckpt_mem 1000000
  )
fi

if [ ! -d "$BUILD/openrlhf" ]; then
  echo "run qwen7b/setup_code.sh first" >&2
  exit 2
fi

ARGS=(
  # Placement: actor and reference colocated on 2 GPUs, 2 vLLM engines
  --ref_num_nodes 1
  --ref_num_gpus_per_node 2
  --reward_num_nodes 0
  --reward_num_gpus_per_node 1
  --actor_num_nodes 1
  --actor_num_gpus_per_node 2
  --vllm_num_engines 2
  --vllm_tensor_parallel_size 1
  --colocate_actor_ref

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
  --num_episodes "$EPISODES"
  --max_epochs 1
  --max_samples 1600
  --prompt_max_len 1024
  --generate_max_len "$RESPONSE"

  # Optimization
  --zero_stage 2
  --bf16
  --actor_init_on_gpu
  --actor_learning_rate "$LR"
  --lr_scheduler_type cosine
  --min_actor_learning_rate_lr 1
  --l2 0.1
  --init_kl_coef "$KL"

  # Sampling and capped-path credit
  --top_p 0.95
  --temperature 1.2
  --min_p "$MINP"
  --invalid_reward "$INVALID"

  # Data and reward
  --prompt_data "$Q/data/math_train_1600.jsonl,1"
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
  --stop_after_updates "$UPDATES"
  --seed "$SEED"
)
if [[ $VARIANT == *-8k ]]; then
  ARGS+=("${LOGGING[@]}")
fi
if [[ $VARIANT == q14-8k ]]; then
  [[ ${TREERL_PILOT:-0} == 1 ]] || { echo "q14 is timing-only" >&2; exit 2; }
  ARGS+=(--adam_offload)
fi

cd "$BUILD"
export PYTHONPATH=$BUILD${PYTHONPATH:+:$PYTHONPATH}
export VLLM_USE_V1=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NUM_GPUS=4
unset RAY_ADDRESS

CUDA_VISIBLE_DEVICES=$GPUS python3 -u "$Q/training/ray_entry.py" "${ARGS[@]}" "${EXTRA[@]}" "${DSF[@]}" 2>&1 \
  | tee "$OUT/training.log"
