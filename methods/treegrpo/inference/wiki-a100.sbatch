#!/usr/bin/env bash
#SBATCH --account=faculty
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
stage=${1:?}
export RUN_COMMIT=${2:?}
suite=${3:-pilot}
case "$suite:$stage" in
  pilot:smoke|pilot:full|comparison:smoke|comparison:full|online:smoke|online:subset|online:full) ;;
  *) exit 2 ;;
esac
[[ $(git rev-parse HEAD) == "$RUN_COMMIT" ]]
git diff --exit-code HEAD -- methods common scripts
unset OUTPUT_ROOT HF_BUCKET WANDB_PROJECT WANDB_ENTITY WANDB_RUN_ID WANDB_RESUME WANDB_RUN_GROUP WANDB_JOB_TYPE
export MCTS_ENV_FILE="$PWD/.env"
source scripts/load-env.sh
: "${WANDB_PROJECT:?}" "${WANDB_ENTITY:?}" "${OUTPUT_ROOT:?}"
base=$OUTPUT_ROOT/treegrpo
out=$base/wiki-$stage-${SLURM_JOB_ID:?}
mkdir -p "$out" "$base/inputs"
echo "$out"
export CUDA_HOME=/apps/local/spack/spack/linux-ubuntu22.04-x86_64/gcc-11.4.0/cuda-12.4.0-6x2avgbzs2ixmr46dmegunvedxgckdue
test -x "$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 WANDB_MODE=online WANDB_DISABLE_CODE=true WANDB_DIR="$out"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/treegrpo-$SLURM_JOB_ID/triton"
export HF_HOME="$base/inputs/hf" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=30
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=1
if [[ $stage == full || $suite != pilot ]]; then
  export HF_HUB_OFFLINE=1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
scripts=methods/treegrpo/inference
py=methods/treerl/.venv/bin/python
if [[ $stage == smoke ]]; then
  uv sync --project methods/treerl --locked --offline
  uv pip install --python "$py" --no-deps --require-hashes -r "$scripts/retriever-requirements.txt"
fi
uv pip freeze --python "$py" >"$out/packages.txt"
grep -Fx 'faiss-gpu-cu12==1.14.1.post1' "$out/packages.txt"
"$py" -B -m unittest discover -s "$scripts" -p 'test_*.py'
"$py" -B -c 'import torch, faiss, vllm; assert torch.cuda.device_count() == faiss.get_num_gpus() == 2 and vllm.__version__ == "0.8.5"'
cp "$scripts/inputs.json" "$out/"
# The dependent stage reuses this checkout, environment and pinned local data.
flock -n "$base/inputs/prepare.lock" "$py" -Bu "$scripts/paired.py" "$stage" "$base/inputs" "$out" --suite "$suite"
test -s "$out/summary.json"
test -s "$out/config.json"
test -s "$out/pairs.jsonl"
