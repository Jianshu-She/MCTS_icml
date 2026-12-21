#!/bin/bash
#SBATCH --job-name=readme-1.5b
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/readme-1.5b-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export VLLM_USE_V1=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.venv/cache-$SLURM_JOB_ID"
case "$1" in tree | chain) arm=$1 ;; *) exit 2 ;; esac
out="outputs/readme-1.5b-$SLURM_JOB_ID/seed45_${arm}/eval"
model="models/tree-vs-chain-qwen2.5-math-1.5b/seed45/${arm}_step50"
echo "Evaluating $model in $out"
python -u inference/evaluate_checkpoint.py --model "$model" --method "$arm" --step 50 \
  --data datasets/eval/minimal_math500.jsonl --output-dir "$out"
python - "$arm" "$out" <<'PY'
import json
import sys
from pathlib import Path

arm, out = sys.argv[1:]
folder = Path(out) / arm / "step_050"
ref = json.loads(Path("results/math500/per_question_correct.json").read_text())[f"seed45_{arm}_step050"]
with (folder / "predictions.jsonl").open() as stream:
    rows = list(map(json.loads, stream))
assert len(rows) == len(ref) == 500 and {r["id"] for r in rows} == set(ref)
assert all(r["tree"]["generated_sequences"] == 30 for r in rows)
report = {}
for i, mode in enumerate(("flat", "tree")):
    expected = sum(pair[i] for pair in ref.values())
    actual = sum(r[mode]["correct"] for r in rows)
    changed = sum(r[mode]["correct"] != ref[r["id"]][i] for r in rows)
    report[mode] = dict(reference=expected, correct=actual, delta=actual-expected, changed_questions=changed)
print(report)
(folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
PY
