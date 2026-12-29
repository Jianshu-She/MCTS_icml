#!/bin/bash
#SBATCH --job-name=treerl7b
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
# Submit through submit-h200.sh from a clean, fixed checkout on Jebel.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
profile=${1:?r1 or m7i}
shift
case "$profile" in
  r1) model=DeepSeek-R1-Distill-Qwen-7B ;;
  m7i) model=Qwen2.5-7B-Instruct ;;
  *) exit 2 ;;
esac
phase=${1:?smoke or full}
export H200_UPDATES=${2:?schedule}
seed=${3:?seed}
commit=${4:?commit}
[[ $phase == smoke || $phase == full ]]
[[ $H200_UPDATES == 100 || $H200_UPDATES == 340 ]]
[[ $seed =~ ^[0-9]+$ && $commit == "$(git rev-parse HEAD)" ]]
changes=$(git status --porcelain -- methods/treerl common scripts)
[[ -z $changes ]] || {
  echo "Dirty training checkout" >&2
  exit 1
}
unset MCTS_ENV_FILE OUTPUT_ROOT WANDB_ENTITY WANDB_PROJECT HF_BUCKET TREERL_CHECKPOINT_HOOK
unset RESUME_STEP RESUME_DIR INIT_FROM_UPDATE RAY_ADDRESS RAY_TEMP VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
unset PYTHONPATH WANDB_RUN_ID WANDB_RESUME WANDB_NAME WANDB_TAGS
source scripts/load-env.sh
: "${WANDB_PROJECT:?Set WANDB_PROJECT in .env}" "${OUTPUT_ROOT:?Set OUTPUT_ROOT in .env}"
[[ $OUTPUT_ROOT == /* && $OUTPUT_ROOT != "$PWD"* ]] || {
  echo "Use an absolute OUTPUT_ROOT outside the run worktree" >&2
  exit 1
}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
test -x "$CUDA_HOME/bin/nvcc"
project=$PWD/methods/treerl
q=$project/qwen7b
root=$OUTPUT_ROOT/treerl
prefix=tree7b-$profile-8k-${H200_UPDATES}-seed$seed
out=$root/$prefix-$phase-${SLURM_JOB_ID:?}
mkdir -p "$root"
mkdir "$out"
mkdir "$out/provenance"
echo "TreeRL $phase $commit on $(hostname) in $out"
export TREERL_SMOKE=0
updates=$H200_UPDATES
if [[ $phase == smoke ]]; then
  export TREERL_SMOKE=1 WANDB_TAGS=smoke
  updates=2
else
  [[ ${5:-} =~ ^[0-9]+$ ]]
  smoke=$root/$prefix-smoke-$5
  [[ -s $smoke/smoke-eval.json && $(cat "$smoke/success") == "$commit" ]] || {
    echo "Missing successful smoke job $5 for this seed, schedule and commit" >&2
    exit 1
  }
fi

export GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3} SAVE_DS=1
export TREERL_7B_BUILD=$out/provenance/build BASE_MODEL=$out/base
export WANDB_DIR=$out WANDB_MODE=${WANDB_MODE:-online}
[[ $WANDB_MODE == online || $WANDB_MODE == offline ]]
export TOKENIZERS_PARALLELISM=false RAY_USAGE_STATS_ENABLED=0 VLLM_USE_V1=0
export MAX_JOBS=2 TORCH_EXTENSIONS_DIR=$out/torch_extensions
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_BUCKET='' TREERL_CHECKPOINT_HOOK=''
printf '%s\n' "$commit" >"$out/provenance/commit"
cp "$0" "$out/provenance/launcher.sbatch"
(cd "$q/data" && sha256sum --check SHA256SUMS)
sha256sum "$project/uv.lock" "$q/data/math_train_1600.jsonl" "$q/patches/treerl_7b.patch" >"$out/provenance/inputs.sha256"
nvidia-smi >"$out/provenance/gpus.txt"
nvcc --version >"$out/provenance/cuda.txt"
df -h "$out"
uv sync --project "$project" --locked
export PATH="$project/.venv/bin:$PATH"
uv pip freeze --python "$project/.venv/bin/python" >"$out/provenance/packages.txt"
"$q/setup_code.sh" "$TREERL_7B_BUILD"
python "$q/training/h200.py" stage "$out" "$profile"
if [[ $phase == full ]]; then
  for f in model.sha256 inputs.sha256 packages.txt gpu; do
    cmp "$smoke/provenance/$f" "$out/provenance/$f"
  done
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
gpu=$(cat "$out/provenance/gpu")
export WANDB_GROUP="$model-TreeRL-$gpu"
python -c 'from deepspeed.ops.op_builder import FusedAdamBuilder; FusedAdamBuilder().load()'
"$q/training/train-7b.sh" "$profile-8k" tree "$seed" "$out"
PYTHONPATH=$TREERL_7B_BUILD python "$q/training/h200.py" verify "$out" "$updates"
printf '%s\n' "$commit" >"$out/success"
echo "Verified $updates TreeRL updates in $out"
