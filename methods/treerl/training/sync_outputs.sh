#!/usr/bin/env bash
# Mirror one run folder to a Hugging Face bucket.
#   training/sync_outputs.sh <run_dir> <hf://buckets/...> [--watch]
# Uses `hf sync` from huggingface_hub >= 2 (`uv tool install huggingface_hub`); the training env's own hf is too old
# for buckets. Checkpoint folders without checkpoint_complete.json are still being written and are skipped, as are
# DeepSpeed optimizer states (_actor_ckpt_*). Nothing is ever deleted, locally or in the bucket.
# --watch repeats every SYNC_INTERVAL seconds (default 600) until it gets SIGTERM; an upload in progress is finished
# first. training/train-1.5b.sh runs it that way.
set -uo pipefail

RUN=${1:?usage: sync_outputs.sh <run_dir> <hf://buckets/...> [--watch]}
RUN=${RUN%/}
DEST=${2:?usage: sync_outputs.sh <run_dir> <hf://buckets/...> [--watch]}
WATCH=${3:-}

# Inside `uv run` the env's old hf comes first on PATH, so prefer the uv tool's.
if [ -n "${HF_CLI:-}" ]; then
  HF=$HF_CLI
elif command -v uv >/dev/null && [ -x "$(uv tool dir --bin)/hf" ]; then
  HF=$(uv tool dir --bin)/hf
else
  HF=hf
fi

sync_once() {
  local args=(--exclude 'ckpt/_actor_ckpt_*')
  local ck
  for ck in "$RUN"/ckpt/*/; do
    [ -d "$ck" ] || continue
    if [ ! -f "$ck/checkpoint_complete.json" ]; then
      args+=(--exclude "ckpt/$(basename "$ck")/")
    fi
  done
  if ! "$HF" sync "$RUN" "$DEST" "${args[@]}" --format quiet; then
    echo "sync_outputs: upload of $RUN to $DEST failed; will retry" >&2
    return 1
  fi
}

if [ "$WATCH" = --watch ]; then
  # Sleep in the background so SIGTERM is handled at once; bash runs the trap only after a foreground command
  # (an upload) has finished.
  sleeper=
  trap '[ -n "$sleeper" ] && kill "$sleeper" 2>/dev/null; exit 0' TERM
  while true; do
    sleep "${SYNC_INTERVAL:-600}" &
    sleeper=$!
    wait "$sleeper"
    sleeper=
    sync_once
  done
else
  sync_once
fi
