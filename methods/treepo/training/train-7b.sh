#!/usr/bin/env bash
# Single node, local Ray, FSDP and vLLM. See README.md for the required Parquet files.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/../../scripts/method-env.sh"
source "$ROOT/configs/rollout.sh"

if [[ $# != 2 || ! $1 =~ ^(tree|dapo)$ || ! $2 =~ ^[0-9]+$ ]]; then
  echo "usage: training/train-7b.sh <tree|dapo> <seed>" >&2
  exit 2
fi
ARM=$1
SEED=$2
RUN_NAME=${RUN_NAME:-seed${SEED}_${ARM}}
method_init treepo "$RUN_NAME"

# Use the data released by the TreePO authors. Override both lists for a new protocol.
DATA_DIR=$(realpath -m "${DATA_DIR:-$ROOT/datasets/treepo}")
TRAIN=${TRAIN_FILES:-"['$DATA_DIR/SimpleRL-simplelr_qwen_level3to5.train.parquet','$DATA_DIR/DeepScaler.train.parquet']"}
VAL=${VAL_FILES:-"['$DATA_DIR/DeepScaler.aime.parquet','$DATA_DIR/SimpleRL-simplelr_qwen_level3to5.test.parquet']"}
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen2.5-7B}
if [[ -d $BASE_MODEL ]]; then
  BASE_MODEL=$(realpath "$BASE_MODEL")
fi
BATCH=${BATCH:-512}
MINI_BATCH=${MINI_BATCH:-32}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
for n in "$BATCH" "$MINI_BATCH" "$GPUS_PER_NODE" "${UPDATES:-1}" "${SAVE_FREQ:-20}"; do
  if [[ ! $n =~ ^[1-9][0-9]*$ ]]; then
    echo "Batch sizes, GPU count and update settings must be positive integers" >&2
    exit 2
  fi
done
if ((BATCH % MINI_BATCH != 0 || (16 * MINI_BATCH) % GPUS_PER_NODE != 0)); then
  echo "MINI_BATCH must divide BATCH and GPUS_PER_NODE must divide 16 * MINI_BATCH" >&2
  exit 2
fi
LOGGERS='[console]'
if [[ -n ${WANDB_PROJECT:-} ]]; then
  LOGGERS='[console,wandb]'
fi

# Both arms use the same DAPO trainer and 16 trajectories per prompt.
ARM_ARGS=(algorithm.adv_estimator=grpo)
if [[ $ARM == tree ]]; then
  tree_options actor_rollout_ref.rollout 16
  ARM_ARGS=(
    algorithm.adv_estimator=tree_reinforce_plus_plus_baseline
    +actor_rollout_ref.actor.tree_subgroup_opt=14
    +algorithm.adv_estimator_param.subtree_std_ds=False
    +algorithm.adv_estimator_param.adv_weight_strategy=average
    "${TREE_ARGS[@]}"
  )
fi

method_run train python -m recipe.dapo.main_dapo \
  "data.train_files=$TRAIN" \
  "data.val_files=$VAL" \
  "+data.seed=$SEED" \
  "data.train_batch_size=$BATCH" \
  "data.gen_batch_size=$((3 * BATCH))" \
  data.truncation=left \
  data.max_prompt_length=1024 \
  data.max_response_length=7168 \
  "actor_rollout_ref.model.path='$BASE_MODEL'" \
  actor_rollout_ref.model.use_remove_padding=True \
  "actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
  actor_rollout_ref.actor.optim.weight_decay=0.1 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.clip_ratio_c=10.0 \
  'actor_rollout_ref.actor.checkpoint.contents=[model,optimizer,extra,hf_model]' \
  actor_rollout_ref.rollout.n=16 \
  "+actor_rollout_ref.rollout.engine_seed=$SEED" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.n=16 \
  algorithm.filter_groups.enable=True \
  algorithm.filter_groups.metric=acc \
  algorithm.filter_groups.max_num_gen_batches=10 \
  reward_model.overlong_buffer.enable=True \
  reward_model.overlong_buffer.len=512 \
  reward_model.overlong_buffer.penalty_factor=1.0 \
  "trainer.n_gpus_per_node=$GPUS_PER_NODE" \
  "trainer.logger=$LOGGERS" \
  "trainer.project_name=${WANDB_PROJECT:-treepo}" \
  "trainer.experiment_name=$RUN_NAME" \
  "trainer.default_local_dir='$RUN_DIR/ckpt'" \
  "hydra.run.dir='$RUN_DIR/train'" \
  trainer.val_before_train=False \
  trainer.test_freq=10 \
  "trainer.save_freq=${SAVE_FREQ:-20}" \
  trainer.total_epochs=20 \
  "trainer.total_training_steps=${UPDATES:-null}" \
  "${ARM_ARGS[@]}"
