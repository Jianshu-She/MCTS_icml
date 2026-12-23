#!/usr/bin/env bash
#SBATCH --job-name=dapo-math500-s45
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
# Submit from methods/dapo. Use afterok if training is still running.
set -euo pipefail
trap 'echo "Evaluation failed (exit $?) at line $LINENO: $BASH_COMMAND" >&2' ERR
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
source ../../scripts/load-env.sh
base=${OUTPUT_ROOT:+$OUTPUT_ROOT/dapo}
out=$(realpath -m "${base:-$PWD/outputs}/${RUN_NAME:-seed45_dapo_1.5b_verl}")
src=$out/provenance
# The original training snapshot can predate support for sharded weights.
report=${EVAL_REPORT:-$PWD/inference/report.py}
data=$src/minimal_math500.jsonl
steps=(20 50 70 100)
if [[ ${DRY_RUN:-0} == 1 ]]; then
  for step in "${steps[@]}"; do
    echo "$out/ckpt/global_step_$step/actor/huggingface -> MATH500 greedy Tree30 Tree16 IID16"
  done
  exit 0
fi

echo "Checking training job ${TRAIN_JOB_ID:?} in $out at $(date -Is)"
[[ $(cat "$out/training.exit") == 0 && $(cat "$out/ckpt/latest_checkpointed_iteration.txt") == 100 ]]
[[ $(cat "$src/training_job") == "${TRAIN_JOB_ID:?}" ]]
cmp "$src/treerl/uv.lock" ../treerl/uv.lock
export PATH="$PWD/../treerl/.venv/bin:$PATH" CUDA_HOME=/usr/local/cuda
export PYTHONPATH="$src/treerl:$src/treerl/inference:$src/training" PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$out/eval/cache" TRITON_CACHE_DIR="$out/eval/cache/triton"
export WANDB_MODE=online WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export WANDB_CACHE_DIR="$out/eval/wandb-cache" WANDB_DATA_DIR="$out/eval/wandb-data"
unset WANDB_RUN_ID WANDB_RESUME WANDB_RUN_GROUP WANDB_JOB_TYPE

python -Bu "$report" --check-only "$out" "${steps[@]}"
if [[ ${CHECK_ONLY:-0} == 1 ]]; then
  exit 0
fi

for step in "${steps[@]}"; do
  model="$out/ckpt/global_step_$step/actor/huggingface"
  folder=$(printf '%s/eval/dapo/step_%03d' "$out" "$step")
  mkdir -p "$folder"
  export WANDB_DIR="$folder"
  echo "Evaluating DAPO update $step at $(date -Is)"
  if [[ ! -s $folder/summary.json ]]; then
    python -Bu "$src/treerl/inference/evaluate_checkpoint.py" \
      --model "$model" --method dapo --step "$step" --seed 20250906 \
      --data "$data" --output-dir "$out/eval" \
      --m 6 --n 2 --t 2 --l 1 --tree-temperature 1.2 --top-p 0.95 \
      --prompt-max-len 1024 --node-max-tokens 1024 >"$folder/greedy-tree30.log" 2>&1
  fi
  # A fresh vLLM engine per decoder reproduces the TreeRL evaluation RNG streams.
  for mode in tree16 iid16; do
    if [[ ! -s $folder/$mode/summary.json ]]; then
      python -Bu "$src/inference/validate.py" "$mode" "$data" "$folder" >"$folder/$mode.log" 2>&1
    fi
  done
  for delay in 0 20 60; do
    [[ -s $folder/verified.json ]] && break
    sleep "$delay"
    python -Bu "$report" "$out" "$step" >>"$folder/upload.log" 2>&1 || continue
  done
  [[ -s $folder/verified.json ]] || {
    echo "See $folder/upload.log" >&2; exit 1
  }
done
