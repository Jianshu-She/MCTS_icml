#!/usr/bin/env bash
# Run in Bash from the main Jebel checkout that ran TreeRL job 25210.
# No arguments preview the request. --prepare imports the code without submitting.
# --submit prepares the fixed checkout and submits one job. Do not sbatch this wrapper.
set -euo pipefail
umask 077

die() { printf '%s\n' "$*" >&2; exit 1; }
mode=${1:---preview}
[[ $# -le 1 ]] || die "Expected at most one option"
case "$mode" in
  --preview | --prepare | --submit) ;;
  *) die "Usage: bash $0 [--preview|--prepare|--submit]" ;;
esac

# A packaged copy pins this revision and includes the missing Git objects below.
revision=''
account=${TREERL_ACCOUNT:-}
ref=refs/heads/feat/treerl-7b-h200
self=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
repo=$(git rev-parse --show-toplevel) || die "Start from your MCTS_icml checkout"
cd "$repo"
[[ -r .env ]] || die "Missing $repo/.env. Use the main cluster checkout from job 25210."
if [[ -z $revision ]]; then
  # The plain source file is also usable from a checkout of the feature branch.
  revision=$(git rev-parse HEAD)
  git cat-file -e "$revision:methods/treerl/qwen7b/training/treerl-14b-h200-8h.sh" ||
    die "Use the packaged script on an older checkout"
fi
[[ $revision =~ ^[0-9a-f]{40}$ ]] || die "Invalid Git revision"
short=${revision:0:8}
worktree=$repo/.worktrees/treerl-14b-8h-$short
job=methods/treerl/qwen7b/training/h200.sbatch

# Qwen2.5-14B-Instruct, BF16, ZeRO-2, CPU Adam offload, two vLLM engines.
# Each update uses 16 MATH prompts x 30 EPTree trajectories (M=6, N=2, L=1, T=2).
# Prompt 1024, generation 8192, LR 1.5e-6, KL 1e-4, temperature 1.2, top-p 0.95.
# A two-update test saves and reloads a checkpoint. Only on success does the
# full run start from the original weights. Both phases share ONE allocation.
seed=45
updates=100
name=t14b-q14-$updates-$seed-$short
slurm=(
  --parsable
  --job-name="$name"
  --partition=h200
  --qos=normal
  --nodes=1
  --ntasks=1
  --gres=gpu:4
  --cpus-per-task=48
  --mem=512G
  --time=08:00:00
  --no-requeue
  --open-mode=append
  --export=ALL
  --output=slurm-%j.out
)
if [[ -n $account ]]; then slurm+=(--account="$account"); fi
args=("$job" q14 pair "$updates" "$seed" "$revision")
printf 'Qwen2.5-14B-Instruct, TreeRL, 2 test updates then up to %s training updates, seed %s\n' "$updates" "$seed"
echo 'Save every 10 updates. Evaluation is separate. Up to 32 H200 GPU-hours, no credit cap.'
printf 'Checkout  %s\n' "$worktree"
printf '%q ' sbatch "${slurm[@]}" "${args[@]}"
printf '\n'
if [[ $mode == --preview ]]; then
  echo 'Preview only. Use --prepare to stage files or --submit to stage and submit.'
  exit 0
fi

if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
  bundle=$(mktemp "${TMPDIR:-/tmp}/treerl-14b.XXXXXXXX")
  trap 'rm -f -- "$bundle"' EXIT
  # The only encoded content in the portable file is a standard incremental Git bundle.
  decode=(-d)
  if [[ $(uname -s) == Darwin ]]; then decode=(-D); fi
  awk '/^# BEGIN TREERL BUNDLE$/ {data=1; next} data && /^#[|]/ {print substr($0,3)}' "$self" |
    base64 "${decode[@]}" >"$bundle"
  git bundle verify "$bundle" || die "Use a clone with the history of job 25210 (4929f22)"
  [[ $(git bundle list-heads "$bundle" "$ref") == "$revision $ref" ]] || die "Wrong bundle revision"
  git fetch --no-tags "$bundle" "$ref"
  git cat-file -e "$revision^{commit}"
fi
if [[ ! -e $worktree ]]; then
  git worktree add --detach "$worktree" "$revision"
  install -m 600 .env "$worktree/.env"
fi
cd "$worktree"
[[ -f .git && $(git rev-parse HEAD) == "$revision" ]] || die "Unexpected checkout at $worktree"
[[ -z $(git status --porcelain -- methods/treerl common scripts) ]] || die "Training files changed in $worktree"
cmp -s "$repo/.env" .env || die "The checkout's .env differs from the original. Check $worktree before submitting."
unset MCTS_ENV_FILE OUTPUT_ROOT WANDB_ENTITY WANDB_PROJECT
source scripts/load-env.sh
: "${WANDB_PROJECT:?Set WANDB_PROJECT in .env}" "${OUTPUT_ROOT:?Set OUTPUT_ROOT in .env}"
[[ $OUTPUT_ROOT == /* && $OUTPUT_ROOT != "$worktree"* ]] || die "Set an absolute OUTPUT_ROOT outside the run checkout"
[[ -r $job && -x methods/treerl/qwen7b/training/train-7b.sh ]] || die "Missing TreeRL training code"
# Jebel may provide uv in the main repository's environment.
if [[ -x $repo/.venv/bin/uv ]]; then export PATH="$repo/.venv/bin:$PATH"; fi
if [[ $mode == --prepare ]]; then
  echo "Prepared $worktree. No job submitted."
  exit 0
fi
command -v uv >/dev/null || die "Put uv on PATH before submitting"
queued=$(squeue --noheader --me --name="$name,$name-test" --format=%i)
[[ -z $queued ]] || die "Already queued or running: $queued"
reply=$(sbatch "${slurm[@]}" "${args[@]}")
id=${reply%%;*}
[[ $id =~ ^[0-9]+$ ]] || die "Check squeue before retrying. Unexpected sbatch output: $reply"
echo "Submitted job $id"
echo "Log       $worktree/slurm-$id.out"
echo "Training  $OUTPUT_ROOT/treerl/tree14b-q14-8k-$updates-seed$seed-full-$id"
echo "Keep $worktree unchanged until the job finishes."
exit 0
