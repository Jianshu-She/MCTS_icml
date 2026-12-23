#!/usr/bin/env bash
#SBATCH --job-name=dapo-1b5-s45
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
# Submit from methods/dapo. Supply GPU, CPU, memory and time requests at submission.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/usr/local/cuda
export PATH="$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"
export WANDB_MODE=online
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
export RAY_TMPDIR="/tmp/dapo-$SLURM_JOB_ID"
export TRITON_CACHE_DIR="$RAY_TMPDIR/triton" TORCH_EXTENSIONS_DIR="$RAY_TMPDIR/torch"
export TORCHINDUCTOR_CACHE_DIR="$RAY_TMPDIR/inductor" HF_DATASETS_CACHE="$RAY_TMPDIR/datasets"
export MAX_JOBS=4 RAY_DEDUP_LOGS=1 PYTHONUNBUFFERED=1
mkdir -p "$RAY_TMPDIR"
exec training/train-1.5b.sh
