#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# Submit from the same repo root and environment as tree-100-1.5b.sbatch.
set -euo pipefail
source scripts/load-env.sh
out=${1:?absolute training run directory required}
step=${2:?checkpoint step required}
[[ $out == /* && $step =~ ^(20|50|70|100)$ ]] || exit 2
ck=$out/ckpt/_actor_global_step$step
[[ -s $ck/checkpoint_complete.json && -s $ck/model.safetensors ]] || exit 1
cd methods/treerl
export PYTHONPATH=$PWD VLLM_USE_V1=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="/tmp/treerl-eval-$SLURM_JOB_ID" TRITON_CACHE_DIR="/tmp/treerl-eval-$SLURM_JOB_ID/triton"
echo "$(date -Is) $(hostname) evaluating $ck"
python -u inference/evaluate_checkpoint.py --model "$ck" --method tree --step "$step" \
  --data datasets/eval/minimal_math500.jsonl --seed 20250906 --output-dir "$out/eval"
folder=$(printf '%s/eval/tree/step_%03d' "$out" "$step")
python - "$folder" "$step" <<'PY'
import json, sys
from pathlib import Path

folder = Path(sys.argv[1])
summary = json.loads((folder / "summary.json").read_text())
rows = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
assert summary["step"] == int(sys.argv[2])
assert summary["num_examples"] == len(rows) == len({r["id"] for r in rows}) == 500
assert all(r["tree"]["generated_sequences"] == 30 for r in rows)
for mode in ("flat", "tree"):
    assert summary[mode + "_correct"] == sum(r[mode]["correct"] for r in rows)
print("MATH500 greedy", summary["flat_correct"], "Tree30", summary["tree_correct"], "out of 500")
PY
if [[ -n ${HF_BUCKET:-} ]]; then
  training/sync_outputs.sh "$folder" "${HF_BUCKET%/}/treerl/$(basename "$out")/eval/tree/$(basename "$folder")"
fi
