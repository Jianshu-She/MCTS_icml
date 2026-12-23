#!/bin/bash
#SBATCH --job-name=treerl-1.5b-a100
#SBATCH --account=faculty
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
# Submit from the repository root on CIAI's long partition.
# Prepare the locked uv environment and download the pinned base model first.
# See docs/agents/ta/work/treerl-a100.md for the account setup and submission command.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
repo=$PWD
project=$repo/methods/treerl
seed=${1:-45}
revision=aafeb0fc6f22cbf0eaeed126eff8be45b0360a35

# Load the repository settings, with environment variables taking precedence.
source scripts/load-env.sh
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to durable storage in the training account}"
# TA login defaults to CUDA 12.0, which failed to compile FusedAdam on CIAI.
if [[ -z ${CUDA_HOME:-} || $CUDA_HOME == /apps/local/nvidia/cuda-12.0 ]]; then
  export CUDA_HOME=/apps/local/spack/spack/linux-ubuntu22.04-x86_64/gcc-11.4.0/cuda-12.4.0-6x2avgbzs2ixmr46dmegunvedxgckdue
fi
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "CUDA toolkit missing at $CUDA_HOME; set CUDA_HOME to a working toolkit directory." >&2
  exit 1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export HF_HOME=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
hub_cache=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}}
export BASE_MODEL=${BASE_MODEL:-$hub_cache/models--Qwen--Qwen2.5-Math-1.5B-Instruct/snapshots/$revision}
if [[ ! -s "$BASE_MODEL/config.json" || ! -s "$BASE_MODEL/model.safetensors" || ! -s "$BASE_MODEL/tokenizer.json" ]]; then
  echo "Missing base model files in $BASE_MODEL. Download revision $revision or set BASE_MODEL to its local directory." >&2
  exit 1
fi
BASE_MODEL=$(realpath "$BASE_MODEL")

mkdir -p "$OUTPUT_ROOT/treerl"
out=$(realpath "$OUTPUT_ROOT/treerl")/seed${seed}_tree_a100_${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}
mkdir "$out"
mkdir "$out/provenance"

# Match the H200 training budget, checkpoint cadence and trace collection.
export LAYOUT=4gpu GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3} UPDATES=100 SAVE_STEPS=10
export SAVE_OPTIMIZER=1 SAVE_BRANCH_TRACES=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export VLLM_USE_V1=0 TOKENIZERS_PARALLELISM=false RAY_USAGE_STATS_ENABLED=0
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$out/torch_extensions} MAX_JOBS=2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_DIR=$out
export HF_BUCKET='' TREERL_CHECKPOINT_HOOK=''
unset RAY_ADDRESS

# Reuse the prepared environment on the compute node without downloading packages.
run=(uv run --project "$project" --locked --no-sync --offline)
gpu=$("${run[@]}" python - <<'PY'
import torch

if torch.cuda.device_count() != 4:
    raise SystemExit(f"Expected four visible GPUs, found {torch.cuda.device_count()}")
devices = [torch.cuda.get_device_properties(i) for i in range(4)]
names = {device.name for device in devices}
if len(names) != 1 or any("A100" not in d.name or "MIG" in d.name for d in devices):
    raise SystemExit(f"Expected four matching full A100 GPUs, found {names}")
print(devices[0].name.removeprefix("NVIDIA ").replace(" ", "-"))
PY
)
export WANDB_GROUP="Qwen2.5-Math-1.5B-Instruct-TreeRL-$gpu"

git rev-parse HEAD >"$out/provenance/commit"
git diff HEAD -- methods/treerl datasets/train common scripts >"$out/provenance/run.diff"
cp "${BASH_SOURCE[0]}" "$out/provenance/launcher.sbatch"
sha256sum methods/treerl/uv.lock datasets/train/minimal_1600.jsonl >"$out/provenance/inputs.sha256"
sha256sum "$BASE_MODEL"/{config.json,model.safetensors,tokenizer.json} >"$out/provenance/model.sha256"
uv pip freeze --python "$("${run[@]}" python -c 'import sys; print(sys.executable)')" >"$out/provenance/packages.txt"
nvcc --version >"$out/provenance/cuda.txt"
nvidia-smi >"$out/provenance/gpus.txt"
df -h "$out"
printf '%s\n' "Training seed $seed on four $gpu GPUs" "Base model: $BASE_MODEL" "Run directory: $out"

# Build the required DeepSpeed CUDA extension once before starting the Ray actors.
"${run[@]}" python -c 'from deepspeed.ops.op_builder import FusedAdamBuilder; FusedAdamBuilder().load()'
"${run[@]}" "$project/training/train-1.5b.sh" tree "$seed" "$out"

# Check that the full run produced the expected saved weights and optimizer state.
for step in $(seq 10 10 100); do
  checkpoint=$out/ckpt/_actor_global_step$step
  if [[ ! -s "$checkpoint/checkpoint_complete.json" || ! -s "$checkpoint/model.safetensors" || ! -d "$out/ckpt/_actor_ckpt_global_step$step/global_step$step" ]]; then
    echo "Missing completed checkpoint or optimizer state for update $step in $out" >&2
    exit 1
  fi
done
test -s "$out/final/model.safetensors"
for rank in 0 1; do
  records=$(wc -l <"$out/calibration/rank-$rank.jsonl")
  if [[ $records != 800 ]]; then
    echo "Expected 800 branch traces for actor rank $rank, found $records" >&2
    exit 1
  fi
done
echo "Completed 100 TreeRL updates: $out"
