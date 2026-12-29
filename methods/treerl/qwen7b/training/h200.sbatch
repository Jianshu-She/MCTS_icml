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
started=$(date +%s)

cd "${SLURM_SUBMIT_DIR:?}"
profile=${1:?r1, m7i or q14}
shift
size=7b
case "$profile" in
  q14) model=Qwen2.5-14B-Instruct; size=14b ;;
  r1) model=DeepSeek-R1-Distill-Qwen-7B ;;
  m7i) model=Qwen2.5-7B-Instruct ;;
  *) exit 2 ;;
esac
phase=${1:?smoke, full, pair or pilot}
export H200_UPDATES=${2:?schedule}
seed=${3:?seed}
commit=${4:?commit}
[[ $H200_UPDATES == 100 || $H200_UPDATES == 340 ]]
[[ $seed =~ ^[0-9]+$ && $commit == "$(git rev-parse HEAD)" ]]
changes=$(git status --porcelain -- methods/treerl common scripts)
[[ -z $changes ]] || {
  echo "Dirty training checkout" >&2
  exit 1
}
if [[ $phase == pair ]]; then
  [[ $profile == q14 ]]
  # Run both stages in this job. Each has a fresh environment and its own W&B run.
  script=$PWD/methods/treerl/qwen7b/training/h200.sbatch
  bash "$script" "$profile" smoke "$H200_UPDATES" "$seed" "$commit"
  exec bash "$script" "$profile" full "$H200_UPDATES" "$seed" "$commit" "${SLURM_JOB_ID:?}"
fi
[[ $phase == smoke || $phase == full || $phase == pilot ]]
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
prefix=tree$size-$profile-8k-${H200_UPDATES}-seed$seed
out=$root/$prefix-$phase-${SLURM_JOB_ID:?}
mkdir -p "$root"
mkdir "$out"
mkdir "$out/provenance"
echo "TreeRL $phase $commit on $(hostname) in $out"
export TREERL_SMOKE=0 TREERL_PILOT=0
updates=$H200_UPDATES
if [[ $phase == pilot ]]; then
  export TREERL_PILOT=1 WANDB_TAGS=timing-pilot PILOT_START="$started" PILOT_JOB_RATE=${5:?hourly job rate}
  minutes=$(python3 "$q/training/pilot.py" limit "$PILOT_JOB_RATE")
  [[ $minutes == "${6:?expected minutes}" && $H200_UPDATES == 100 ]]
  printf 'credits_per_job_hour=%s\nmax_minutes=%s\n' "$PILOT_JOB_RATE" "$minutes" >"$out/provenance/budget"
  updates=3
elif [[ $phase == smoke ]]; then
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
export TREERL_7B_BUILD=$out/provenance/build BASE_MODEL=$out/Qwen-base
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
if [[ $phase == pilot ]]; then
  patch -s -f -F0 -p1 -d "$TREERL_7B_BUILD" <"$q/patches/timing.patch"
  cp "$q/training/pilot.py" "$TREERL_7B_BUILD/openrlhf/pilot.py"
fi
python "$q/training/h200.py" stage "$out" "$profile"
if [[ $phase == full ]]; then
  for f in model.sha256 inputs.sha256 packages.txt gpu; do
    cmp "$smoke/provenance/$f" "$out/provenance/$f"
  done
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
gpu=$(cat "$out/provenance/gpu")
export WANDB_GROUP="$model-TreeRL-$gpu"
if [[ $profile == q14 ]]; then
  python -c 'from deepspeed.ops.op_builder import CPUAdamBuilder; CPUAdamBuilder().load()'
else
  python -c 'from deepspeed.ops.op_builder import FusedAdamBuilder; FusedAdamBuilder().load()'
fi
"$q/training/train-7b.sh" "$profile-8k" tree "$seed" "$out"
if [[ $phase == pilot ]]; then
  test -s "$out/timing.json"
fi
PYTHONPATH=$TREERL_7B_BUILD python "$q/training/h200.py" verify "$out" "$updates"
printf '%s\n' "$commit" >"$out/success"
echo "Verified $updates TreeRL updates in $out"
