#!/usr/bin/env bash
# Single-node upstream multi-hop QA recipes. Usage: training/train-3b.sh tree|chain RUN_NAME
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/../../scripts/method-env.sh"

if [[ $# != 2 ]]; then
  echo "Usage: $0 tree|chain RUN_NAME" >&2
  exit 2
fi
RUN_NAME=$2
method_init treegrpo "$RUN_NAME"
case $1 in
  tree)
    module=verl.trainer.main_ppo_format_ts
    arm=(
      algorithm.adv_estimator=tree
      actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285
      actor_rollout_ref.rollout.tree_search=true
      actor_rollout_ref.rollout.ts_m=2
      actor_rollout_ref.rollout.ts_n=2
      actor_rollout_ref.rollout.ts_l=1
      actor_rollout_ref.rollout.ts_k=3
      actor_rollout_ref.rollout.reward_mode=base
      actor_rollout_ref.rollout.expand_mode=random
      actor_rollout_ref.rollout.n_agent=1
    )
    ;;
  chain)
    module=verl.trainer.main_ppo_format
    arm=(
      algorithm.adv_estimator=grpo
      actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.5
      actor_rollout_ref.rollout.n_agent=4
    )
    ;;
  *)
    echo "Unknown arm '$1', use tree or chain" >&2
    exit 2
    ;;
esac

GPUS_PER_NODE=${GPUS_PER_NODE:-8}
if [[ ! $GPUS_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
  echo "GPUS_PER_NODE must be a positive integer" >&2
  exit 2
fi
data=$(realpath -m "${DATA_DIR:-$ROOT/../../datasets/treegrpo}")
model=${BASE_MODEL:-Qwen/Qwen2.5-3B}
if [[ -d $model ]]; then
  model=$(realpath "$model")
fi
if [[ ${DRY_RUN:-0} != 1 && (! -f $data/train.parquet || ! -f $data/test.parquet) ]]; then
  echo "Expected train.parquet and test.parquet in $data" >&2
  exit 1
fi
logger='[console]'
if [[ -n ${WANDB_PROJECT:-} ]]; then
  logger='[console,wandb]'
fi

export WG_BACKEND=ray VLLM_ATTENTION_BACKEND=XFORMERS VLLM_USE_V1=0 TORCH_NCCL_AVOID_RECORD_STREAMS=1
export RAY_ADDRESS=local RAY_gsc_rpc_server_reconnect_timeout_s=100
method_run train python -m "$module" \
  "${arm[@]}" \
  data.train_files="$data/train.parquet" \
  data.val_files="$data/test.parquet" \
  data.train_batch_size="$((GPUS_PER_NODE * 64))" \
  data.val_batch_size="$((GPUS_PER_NODE * 16))" \
  data.max_prompt_length=4096 \
  data.max_response_length=500 \
  data.max_start_length=2048 \
  data.max_obs_length=500 \
  actor_rollout_ref.model.path="$model" \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.actor.policy_loss=grpo \
  actor_rollout_ref.actor.optim.lr="${LR:-1e-6}" \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.ppo_mini_batch_size="$((GPUS_PER_NODE * 8))" \
  actor_rollout_ref.actor.ppo_micro_batch_size="$((GPUS_PER_NODE * 4))" \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.grad_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.actor.state_masking=true \
  actor_rollout_ref.rollout.log_prob_micro_batch_size="$((GPUS_PER_NODE * 4))" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.temperature=1 \
  +actor_rollout_ref.rollout.disable_log_stats=true \
  +actor_rollout_ref.rollout.enable_chunked_prefill=true \
  actor_rollout_ref.ref.log_prob_micro_batch_size="$((GPUS_PER_NODE * 4))" \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  trainer.logger="$logger" \
  +trainer.val_only=false \
  +trainer.val_before_train=false \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node="$GPUS_PER_NODE" \
  trainer.nnodes=1 \
  trainer.save_freq=60 \
  trainer.test_freq=60 \
  trainer.project_name="${WANDB_PROJECT:-Tree-GRPO}" \
  trainer.experiment_name="$RUN_NAME" \
  trainer.total_epochs=2 \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS:-180}" \
  trainer.default_local_dir="$RUN_DIR/ckpt" \
  hydra.run.dir="$RUN_DIR/hydra" \
  reward_model.structure_format_score=0.2 \
  reward_model.final_format_score=0.1 \
  reward_model.retrieval_score=0 \
  max_turns=3 \
  retriever.url="${RETRIEVER_URL:-http://127.0.0.1:8000/retrieve}" \
  retriever.topk=3
