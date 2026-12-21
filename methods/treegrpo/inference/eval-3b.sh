#!/usr/bin/env bash
# Greedy multi-hop validation only. Usage: inference/eval-3b.sh HF_MODEL_DIR RUN_NAME
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/../../scripts/method-env.sh"
if [[ $# != 2 || -z $1 ]]; then
  echo "Usage: $0 HF_MODEL_DIR RUN_NAME" >&2
  exit 2
fi
model=$(realpath -m "$1")
RUN_NAME=$2
method_init treegrpo "$RUN_NAME"
data=$(realpath -m "${DATA_DIR:-$ROOT/../../datasets/treegrpo}/test.parquet")
gpus=${GPUS_PER_NODE:-1}
if [[ ! $gpus =~ ^[1-9][0-9]*$ ]]; then
  echo "GPUS_PER_NODE must be a positive integer" >&2
  exit 2
fi
if [[ ${DRY_RUN:-0} != 1 && (! -f $model/config.json || ! -f $data) ]]; then
  echo "Expected $model/config.json and $data" >&2
  exit 1
fi
export WG_BACKEND=ray VLLM_ATTENTION_BACKEND=XFORMERS VLLM_USE_V1=0 TORCH_NCCL_AVOID_RECORD_STREAMS=1
method_run eval python inference/validate.py \
  data.val_files="$data" \
  data.val_batch_size="$((gpus * 16))" \
  data.max_prompt_length=4096 \
  data.max_response_length=500 \
  data.max_start_length=2048 \
  data.max_obs_length=500 \
  actor_rollout_ref.model.path="$model" \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.temperature=0 \
  +actor_rollout_ref.rollout.disable_log_stats=true \
  +actor_rollout_ref.rollout.enable_chunked_prefill=true \
  trainer.n_gpus_per_node="$gpus" \
  hydra.run.dir="$RUN_DIR/hydra" \
  max_turns=3 \
  retriever.url="${RETRIEVER_URL:-http://127.0.0.1:8000/retrieve}" \
  retriever.topk=3
