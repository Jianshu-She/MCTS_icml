#!/usr/bin/env bash
# From the repo root, freeze the inputs for online-checkpoints.sbatch. No job submission.
set -euo pipefail
umask 077
training=outputs/treerl/seed45_tree
model=$training/ckpt/_actor_global_step100
prior=$training/eval/tree16-25210/step_100
out=$training/eval/online-25210
src=$out/provenance
method=methods/treerl
mkdir "$out"
mkdir -p "$src/$method/inference"
cp "$prior/tree16/config.json" "$src/tree16-config.json"
cp "$prior/verified.json" "$src/tree16-verified.json"
cp datasets/eval/minimal_math500.jsonl "$src/"
cp "$method"/{uv.lock,pyproject.toml} "$src/$method/"
cp "$method"/inference/{latency,latency_report,resume_latency,evaluate_checkpoint,calibrate_threshold}.py \
  "$method"/inference/{online_calibration,online_report,test_online_calibration,test_latency,test_calibrate_threshold}.py \
  "$method"/inference/{online-checkpoints.sbatch,prepare-online.sh} "$src/$method/inference/"
tar --exclude=__pycache__ -cf - "$method/openrlhf" | tar -C "$src" -xf -
git rev-parse HEAD >"$src/commit"
git diff HEAD -- "$method" scripts/load-env.sh >"$src/run.diff"
while IFS= read -r file; do
  git diff --no-index -- /dev/null "$file" >>"$src/run.diff" || test "$?" -eq 1
done < <(git ls-files --others --exclude-standard "$method/inference")
sha256sum "$model"/* "$training"/calibration/rank-{0,1}.jsonl "$training/wandb-traces/verified.json" \
  "$training/provenance/datasets/train/minimal_1600.jsonl" scripts/load-env.sh >"$src/inputs.sha256"
"$method/.venv/bin/python" -B - "$src" "$model" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

src, model = map(Path, sys.argv[1:])
config = json.loads((src / "tree16-config.json").read_text())
assert config["optimizer_update"] == 100 and config["training_seed"] == 45
assert Path(config["model"]) == model.resolve()
assert json.loads((model / "checkpoint_complete.json").read_text()) == {"global_step": 100, "status": "complete"}
assert config["dataset_sha256"] == hashlib.sha256((src / "minimal_math500.jsonl").read_bytes()).hexdigest()
assert f'{config["model_safetensors_sha256"]}  {model}/model.safetensors' in (src / "inputs.sha256").read_text().splitlines()
PY
(cd "$src" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >"$out/files.sha256"
mv "$out/files.sha256" "$src/files.sha256"
echo "Frozen snapshot at $src"
