#!/usr/bin/env bash
# Preview with DRY_RUN=1 GPUS_PER_NODE=2 training/train-1.5b.sh.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/.." && pwd)
repo=$(cd "$root/../.." && pwd)
source "$repo/scripts/load-env.sh"
cd "$root"
python="$root/.venv/bin/python"
if [[ ! -x $python ]]; then
  echo "Run uv sync --locked in $root first." >&2
  exit 1
fi

model=${BASE_MODEL:-$repo/models/Qwen2.5-Math-1.5B-Instruct}
base=${OUTPUT_ROOT:+$OUTPUT_ROOT/dapo}
name=${RUN_NAME:-seed45_dapo_1.5b_verl}
if [[ ! $name =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]]; then
  echo 'Invalid RUN_NAME' >&2
  exit 2
fi
out=$(realpath -m "${base:-$root/outputs}/$name")
gpus=${GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:?set GPUS_PER_NODE for a local preview}}
cpus=${SLURM_CPUS_PER_TASK:-48}
if [[ ! $gpus =~ ^[1-9][0-9]*$ ]] || ((16 % gpus != 0)); then
  echo 'GPU count must divide 16' >&2
  exit 2
fi

# W&B groups use the detected GPU model (below).
loggers='[console]'
experiment_name=$name
if [[ -n ${WANDB_PROJECT:-} ]]; then
  loggers='[console,wandb]'
  experiment_name="training-${name#training-}"
  export WANDB_RUN_ID="dapo-1b5-s45-${SLURM_JOB_ID:-local}" WANDB_RESUME=never WANDB_JOB_TYPE=training
fi

export PYTHONPATH="$root:$src" PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0
export HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HYDRA_FULL_ERROR=1
export WANDB_DIR="$out" WANDB_CONSOLE=off WANDB_DISABLE_CODE=true WANDB_INIT_TIMEOUT=180
unset RAY_ADDRESS

# The installed verl wheel provides ppo_trainer. Our YAML overrides the upstream DAPO defaults.
cmd=(
  "$python" -u -m recipe.dapo.main_dapo
  --config-dir "$root" 'hydra.searchpath=[pkg://verl.trainer.config]' +configs=dapo-1.5b
  "data.train_files=['$out/train.parquet']"
  "actor_rollout_ref.model.path='$model'"
  "custom_reward_function.path='$src/reward.py'"
  "trainer.n_gpus_per_node=$gpus" "ray_init.num_cpus=$cpus"
  "trainer.logger=$loggers" "trainer.project_name='${WANDB_PROJECT:-dapo}'"
  "trainer.experiment_name='$experiment_name'"
  "trainer.default_local_dir='$out/ckpt'" "hydra.run.dir='$out/train'"
)

# Hydra prints the resolved job config and exits before entering the trainer.
if [[ ${DRY_RUN:-0} == 1 ]]; then
  exec "${cmd[@]}" --cfg job --resolve
fi

# Keep a self-contained record even when the launch scripts are uncommitted.
umask 077
mkdir -p "$(dirname "$out")"
if ! mkdir "$out"; then
  echo "Choose a fresh RUN_NAME for $out" >&2
  exit 1
fi
mkdir "$out/provenance"
git -C "$repo" rev-parse HEAD >"$out/provenance/commit"
git -C "$repo" diff HEAD -- methods/dapo methods/treerl/inference/evaluate_checkpoint.py >"$out/provenance/run.diff"
cp -RL training inference configs recipe pyproject.toml uv.lock .python-version README.md "$out/provenance/"
mkdir -p "$out/provenance/treerl/inference"
cp -R ../treerl/{openrlhf,uv.lock} "$out/provenance/treerl/"
cp ../treerl/inference/evaluate_checkpoint.py "$out/provenance/treerl/inference/"
cp "$repo/datasets/eval/minimal_math500.jsonl" "$out/provenance/"
printf '%q ' "${cmd[@]}" >"$out/provenance/command.sh"
printf '\n' >>"$out/provenance/command.sh"
cp "$repo/datasets/train/minimal_1600.jsonl" "$out/provenance/"
"$python" "$src/prepare.py" "$out/train.parquet"

gpu=$("$python" - "$out" "$gpus" <<'CHECK'
import json
import sys
from pathlib import Path

import torch

names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(names) != int(sys.argv[2]):
    raise RuntimeError(f"GPU count differs from the requested allocation: {names}")
(Path(sys.argv[1]) / "gpus.json").write_text(json.dumps(names))
print(names[0].removeprefix("NVIDIA ").replace(" ", "-"))
CHECK
)
if [[ -n ${WANDB_PROJECT:-} ]]; then
  group="$(basename "$model")-DAPO-$gpu"
  export WANDB_RUN_GROUP="${WANDB_GROUP:-${WANDB_RUN_GROUP:-$group}}"
fi
printf '%s\n' "${SLURM_JOB_ID:-local}" >"$out/provenance/training_job"
printf '%s\n' "${WANDB_RUN_ID:-}" >"$out/provenance/training_run"
printf '%s\n' "${WANDB_RUN_GROUP:-}" >"$out/provenance/training_group"

# The separate HF client watches only completed model exports at steps 50 and 100.
publisher=
if [[ -n ${HF_BUCKET:-} ]]; then
  hf_python=${HF_PYTHON:-${UV_TOOL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools}/huggingface-hub/bin/python}
  if [[ ! -x $hf_python ]]; then
    echo 'Set HF_PYTHON to the standalone HF environment' >&2
    exit 1
  fi
  "$hf_python" -u "$src/publish.py" "$out" >"$out/upload.log" 2>&1 &
  publisher=$!
fi

status=0
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "${cmd[@]}" 2>&1 | tee "$out/training.log" || status=$?
echo "$status" >"$out/training.exit"
upload_status=0
if [[ -n $publisher ]]; then
  wait "$publisher" || upload_status=$?
fi
((status == 0)) || exit "$status"
((upload_status == 0)) || exit "$upload_status"
[[ $(cat "$out/ckpt/latest_checkpointed_iteration.txt") == 100 ]]
