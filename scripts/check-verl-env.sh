#!/usr/bin/env bash
# Offline check for the Linux GPU dependencies of each verl fork. Run after uv sync --locked.
set -euo pipefail
case ${1:-} in
  treepo | treegrpo) ;;
  *)
    echo "Usage: $0 treepo|treegrpo" >&2
    exit 2
    ;;
esac
cd "$(dirname "$0")/../methods/$1"
export UV_OFFLINE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 VLLM_USE_V1=0
uv lock --check --python .venv/bin/python
uv pip check --python .venv/bin/python
# The official FlashAttention wheel includes a CUDA suffix in its filename only.
# Check its installed metadata and source URL directly, avoiding a reinstall.
uv sync --locked --check --inexact --no-install-package flash-attn --python .venv/bin/python
.venv/bin/python -B - <<'PY'
import json
import platform
import tomllib
from importlib.metadata import distribution
from pathlib import Path

root = Path.cwd()
if platform.python_version() != Path(".python-version").read_text().strip():
    raise SystemExit("Interpreter differs from .python-version")
packages = tomllib.loads(Path("uv.lock").read_text())["package"]
wheel = next(p for p in packages if p["name"] == "flash-attn")
installed = distribution("flash-attn")
url = json.loads(installed.read_text("direct_url.json") or "{}").get("url")
if installed.version != wheel["version"] or url != wheel["source"]["url"]:
    raise SystemExit("FlashAttention version or wheel URL differs from uv.lock")

import torch
import flash_attn
import mcts_common
import verl
from verl.workers.fsdp_workers import ActorRolloutRefWorker

if Path(verl.__file__).resolve().parent != root / "verl":
    raise SystemExit(f"Wrong verl fork at {verl.__file__}")
if Path(mcts_common.__file__).resolve().parent != root.parents[1] / "common/src/mcts_common":
    raise SystemExit(f"Wrong common package at {mcts_common.__file__}")
print(f"{root.name} OK with Python {platform.python_version()}, torch {torch.__version__}, verl {verl.__version__}")
PY
