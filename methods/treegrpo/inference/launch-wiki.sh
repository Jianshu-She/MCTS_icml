#!/usr/bin/env bash
# Run from the detached snapshot with its own .env. Defaults to a read-only check.
set -euo pipefail
umask 077
mode=${1:---check}
suite=${2:-pilot}
[[ $# -le 3 && ($mode == --check || $mode == --submit) ]] || exit 2
[[ $suite == pilot || $suite == comparison || $suite == online ]] || exit 2
[[ $# -lt 3 || ($suite == online && ($3 == subset || $3 == full)) ]] || exit 2
if git symbolic-ref -q HEAD >/dev/null; then
  echo 'A frozen detached checkout is required' >&2
  exit 1
fi
sha=$(git rev-parse HEAD)
test -r .env
test -z "$(git status --porcelain -- methods common scripts)"
unset OUTPUT_ROOT HF_BUCKET WANDB_PROJECT WANDB_ENTITY
export MCTS_ENV_FILE="$PWD/.env"
source scripts/load-env.sh
: "${OUTPUT_ROOT:?}" "${WANDB_ENTITY:?}" "${WANDB_PROJECT:?}"
test -w "$OUTPUT_ROOT"
command -v sbatch squeue uv flock
base=$OUTPUT_ROOT/treegrpo
script=methods/treegrpo/inference/wiki-a100.sbatch
test -r "$script"
bash -n "$script"
name=treegrpo-${sha:0:10}
next=full
smoke_hours=03
next_hours=06
if [[ $suite != pilot ]]; then
  name=tree30-${sha:0:10}
  if [[ $suite == online ]]; then
    next=${3:-subset}
    smoke_hours=01
    if [[ $next == full ]]; then
      name=online100-${sha:0:10}
    else
      name=online-${sha:0:10}
      next_hours=02
    fi
  fi
  manifest=methods/treegrpo/inference/inputs.json
  revision=$(sha256sum "$manifest")
  inputs=$base/inputs/${revision:0:16}
  for file in index/part_aa index/part_ab corpus/passages.jsonl corpus/offsets.u64 agent/config.json encoder/config.json; do
    test -s "$inputs/$file" || { echo "Missing comparison input $inputs/$file" >&2; exit 1; }
  done
  echo "Reuse $inputs for $suite"
fi
printf 'Snapshot %s\nLog folder %s\n' "$sha" "$base"
df -h "$OUTPUT_ROOT"
if [[ $mode == --check ]]; then
  echo "No submission. Planned $name-smoke (${smoke_hours}h) and $name-$next (${next_hours}h), two GPUs each."
  exit 0
fi
mkdir -p "$base"
queued=$(squeue --noheader --name="$name-smoke,$name-$next" --format=%i)
if [[ -n $queued ]]; then
  echo "Run already queued: $queued" >&2
  exit 1
fi
record=$base/$name.jobs
# Atomically reserve this name and leave evidence even after a lost SSH reply.
(set -o noclobber; printf 'commit %s\n' "$sha" >"$record")
submit_stage() {
  local stage=$1 hours=$2 reply
  shift 2
  reply=$(sbatch --parsable --time="$hours:00:00" --job-name="$name-$stage" \
    --output="$base/$name-$stage-%j.log" "$@" "$script" "$stage" "$sha" "$suite")
  job=${reply%%;*}
  [[ $job =~ ^[0-9]+$ ]] || { echo "Invalid sbatch reply $reply" >&2; exit 1; }
  printf '%s %s\n' "$stage" "$job" | tee -a "$record"
}
submit_stage smoke "$smoke_hours"
submit_stage "$next" "$next_hours" --dependency="afterok:$job" --kill-on-invalid-dep=yes
