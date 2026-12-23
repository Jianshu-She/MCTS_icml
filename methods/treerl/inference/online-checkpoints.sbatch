#!/usr/bin/env bash
#SBATCH --job-name=treerl-online-100
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=outputs/treerl/seed45_tree/eval/online-25210/slurm-%j.log
set -euo pipefail
trap 'echo "Failed on line $LINENO: $BASH_COMMAND" >&2' ERR
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/load-env.sh
training="$PWD/outputs/treerl/seed45_tree"
model="$training/ckpt/_actor_global_step100"
out="$training/eval/online-25210"
src="$out/provenance"
scripts="$src/methods/treerl/inference"
export PATH="$PWD/methods/treerl/.venv/bin:$PATH" CUDA_HOME=/usr/local/cuda
export PYTHONPATH="$src/methods/treerl" PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$out/cache" TRITON_CACHE_DIR="$out/cache/triton"
export WANDB_MODE=online WANDB_DIR="$out" WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export WANDB_CACHE_DIR="$out/wandb-cache" WANDB_DATA_DIR="$out/wandb-data"
unset WANDB_RUN_ID WANDB_RESUME WANDB_RUN_GROUP WANDB_JOB_TYPE
(cd "$src" && sha256sum --check --quiet files.sha256)
sha256sum --check --quiet "$src/inputs.sha256"
cmp "$src/methods/treerl/uv.lock" methods/treerl/uv.lock
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
mkdir "$out/step_100"
echo "$SLURM_JOB_ID" >"$out/step_100/job"
for calibration in last10 fresh50; do
  folder="$out/step_100/online_$calibration"
  python -Bu "$scripts/online_calibration.py" "$calibration" "$training" "$folder"
  for target in p50 p95; do
    threshold=$(python -c 'import json,sys; print(json.load(sys.stdin)["thresholds_nats"][sys.argv[1]])' \
      "$target" <"$folder/calibration.json")
    echo "$calibration $target at $threshold nats, $(date -Is)"
    # Restart vLLM to reset the RNG and prefix cache for each measurement.
    python -Bu "$scripts/latency.py" --procedures online_tree --threshold "$threshold" \
      --model "$model" --data "$src/minimal_math500.jsonl" --out "$folder/$target" \
      --seed 20250906 --cap 1024 --prompt-cap 1024 --temperature 1.2 --top-p 0.95 --min-p 0.0 \
      --warmup-id test/precalculus/801.json
  done
  for delay in 0 20 60; do
    sleep "$delay"
    if python -Bu "$scripts/online_report.py" "$out" "$calibration"; then break; fi
  done
  [[ -s "$folder/verified.json" ]] || echo "W&B verification pending for $calibration" >&2
done
test -s "$out/step_100/online_last10/verified.json"
test -s "$out/step_100/online_fresh50/verified.json"
