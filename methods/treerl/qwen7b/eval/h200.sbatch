#!/bin/bash
#SBATCH --job-name=treerl7b-eval
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
# Post-training evaluation only. Submit through training/submit-h200.sh.
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
profile=$1
steps=$2
seed=$3
train=$4
commit=$5
gate=$6
case "$profile" in
  q14) size=14b ;;
  m7i | r1) size=7b ;;
  *) exit 2 ;;
esac
[[ $steps == 100 || $steps == 340 ]]
[[ $train =~ ^[0-9]+$ && $seed =~ ^[0-9]+$ && $commit == "$(git rev-parse HEAD)" ]]
changes=$(git status --porcelain -- methods/treerl common scripts)
[[ -z $changes ]] || { echo "Dirty evaluation checkout" >&2; exit 1; }
unset MCTS_ENV_FILE OUTPUT_ROOT WANDB_ENTITY WANDB_PROJECT
unset WANDB_RUN_ID WANDB_RESUME WANDB_NAME WANDB_TAGS WANDB_RUN_GROUP WANDB_JOB_TYPE
source scripts/load-env.sh
: "${WANDB_PROJECT:?Set WANDB_PROJECT in .env}" "${OUTPUT_ROOT:?Set OUTPUT_ROOT in .env}"
out=$OUTPUT_ROOT/treerl/tree$size-$profile-8k-$steps-seed$seed-full-$train
[[ $(cat "$out/success") == "$commit" && $(cat "$out/provenance/commit") == "$commit" ]]
project=$PWD/methods/treerl
q=$project/qwen7b
export PATH="$project/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export PYTHONPATH="$project:$q/training" PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_V1=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=${WANDB_MODE:-online} OMP_NUM_THREADS=4
[[ $WANDB_MODE == online || $WANDB_MODE == offline ]]
if [[ $gate == smoke ]]; then
  step=20
  dest=$out/eval/smoke-${SLURM_JOB_ID:?}
  limit=2
else
  [[ $gate =~ ^[0-9]+$ && $(cat "$out/eval/smoke-$gate/success") == "$commit" ]]
  step=${SLURM_ARRAY_TASK_ID:?}
  [[ $step =~ ^[1-9][0-9]*$ ]] && ((step <= steps && step % 20 == 0)) || exit 2
  dest=$(printf '%s/eval/tree/step_%03d' "$out" "$step")
  limit=500
  if [[ -s $dest/success && $(cat "$dest/success") == "$commit" && -s $dest/summary.json ]]; then
    echo "Already evaluated step $step"
    exit 0
  fi
fi
mkdir -p "$dest"
export WANDB_DIR="$dest" XDG_CACHE_HOME="$dest/cache"
export TRITON_CACHE_DIR="$dest/cache/triton"
(cd "$q/data" && sha256sum --check SHA256SUMS)
sha256sum --check "$out/provenance/inputs.sha256"
uv pip freeze --python "$project/.venv/bin/python" >"$dest/packages.txt"
cmp "$dest/packages.txt" "$out/provenance/packages.txt"
echo "MATH500 $profile training job $train, checkpoint $step, $limit questions"
# Start each decoder in a fresh process with its own vLLM RNG stream.
for mode in iid30 tree30 report; do
  "$project/.venv/bin/python" -Bu "$q/eval/evaluate_h200.py" "$mode" "$out" "$dest" "$step" "$limit" "$profile" "$seed" "$train" \
    2>&1 | tee "$dest/$mode-${SLURM_JOB_ID:?}.log"
done
test -s "$dest/summary.json"
printf '%s\n' "$commit" >"$dest/success"
