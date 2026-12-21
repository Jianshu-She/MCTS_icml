#!/usr/bin/env bash
# Standalone evaluation keeps the selected generator identical for any trained policy.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/../../scripts/method-env.sh"
source "$ROOT/configs/rollout.sh"
if [[ $# != 4 ]]; then
  echo "usage: inference/eval-7b.sh <model> <data.parquet> <procedure> <run_name>" >&2
  exit 2
fi
MODEL=$1
if [[ -d $MODEL ]]; then
  MODEL=$(realpath "$MODEL")
fi
DATA=$(realpath -m "$2")
PROC=$3
PROMPT=1024 RESPONSE=7168 MEMORY=0.8 GPUS=1
ENGINE_ARGS=()
case $PROC in
  greedy) K=1 TEMP=0 ;;
  iid6 | tree6) K=6 TEMP=0.7 ;;
  iid16 | tree16) K=16 TEMP=1.0 ;;
  paper-iid16 | paper-tree16)
    # run_treepo_eval.sh sets the sampling parameters. Table 2 specifies the tree.
    K=16 TEMP=0.6 PROMPT=2048 RESPONSE=16384 MEMORY=0.6 GPUS=2
    ENGINE_ARGS=(
      rollout.tensor_model_parallel_size=2
      rollout.enable_chunked_prefill=False
      rollout.max_num_batched_tokens=36864
    )
    if [[ ${GPUS_PER_NODE:-2} != 2 ]]; then
      echo "The paper comparison uses two GPUs" >&2
      exit 2
    fi
    ;;
  *)
    echo "Expected greedy, iid6, tree6, iid16, tree16, paper-iid16 or paper-tree16" >&2
    exit 2
    ;;
esac
method_init treepo "$4"
TREE_ARGS=()
if [[ $PROC == paper-tree16 ]]; then
  tree_options rollout "$K" 8 2048 8
elif [[ $PROC == tree* ]]; then
  tree_options rollout "$K"
fi
OUT=$RUN_DIR/eval/$PROC
if [[ ${DRY_RUN:-0} != 1 ]]; then
  if [[ ! -f $DATA ]]; then
    echo "Missing evaluation set $DATA" >&2
    exit 2
  fi
  if [[ -e $OUT/responses.parquet ]]; then
    echo "Existing predictions at $OUT. Choose another run name." >&2
    exit 2
  fi
fi

# main_generation repeats IID prompts K times, so rollout.n must stay at 1.
# In tree mode the same module sends one prompt and the sampler grows K leaves.
method_run "generate-$PROC" python -m verl.trainer.main_generation \
  "model.path='$MODEL'" \
  "data.path='$DATA'" \
  "data.output_path='$OUT/responses.parquet'" \
  "data.batch_size=${EVAL_BATCH:-16}" \
  "data.n_samples=$K" \
  "trainer.n_gpus_per_node=${GPUS_PER_NODE:-$GPUS}" \
  "+rollout.engine_seed=${EVAL_SEED:-0}" \
  "rollout.temperature=$TEMP" \
  rollout.top_k=-1 \
  rollout.top_p=1.0 \
  "rollout.prompt_length=$PROMPT" \
  "rollout.response_length=$RESPONSE" \
  "rollout.gpu_memory_utilization=$MEMORY" \
  "${ENGINE_ARGS[@]}" \
  rollout.enforce_eager=False \
  rollout.free_cache_engine=False \
  "hydra.run.dir='$OUT'" \
  "${TREE_ARGS[@]}"

method_run "score-$PROC" python -m inference.score "$OUT/responses.parquet" "$K"
