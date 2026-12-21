---
status: done
parent:
depends-on: []
updated: 2026-12-21
---

# TreePO and Tree-GRPO integration

**Outcome** — Both methods installed and passed the 2026-12-21 environment and launcher checks below.

## Problem

Add the two remaining tree methods from the validation-mismatch paper alongside TreeRL. The paper's
Table 2 compares each method with DAPO on the same prompts and trajectory budget. A runnable native
recipe alone cannot establish a reproduction.

## What we did

### Decisions

- User approved parallel integration, requested reproducible environments and readable project files,
  and ruled out launching training. The agent chose directory ownership in this checkout because
  the per-method migration is still uncommitted.
- Keep each upstream fork in its method, preserve upstream licenses, isolate large Git imports and
  generated lockfiles from handwritten launchers. Each project uses the existing editable common package.
- Agent retained the published method interfaces and kept uncertain paper settings open. No new
  experimental baseline, seeds, training data or grading changes were approved.

## Subproblems

- [TreePO](treepo.md)
- [Tree-GRPO](treegrpo.md)

## History

### 2026-12-21 — Remove uv environment limits

Removed `tool.uv.environments` from both methods at the user's request. Platform markers now
apply only to vLLM, the FlashAttention wheel and optional GPU FAISS. Regenerated both locks
without changing any previous package versions or sources. Only Windows-specific colorama
was added. Both offline Linux checks and the Tree-GRPO retriever dependency check passed.

### 2026-12-21 — Environment and launcher checks

Installed both locked Linux x86-64 environments using uv 0.13.16 and CPython 3.12.16. The offline
`scripts/check-verl-env.sh` checks passed for both forks, including PyTorch 2.6.0+cu124, FlashAttention,
the local verl worker and editable common package. uv reported a pending FlashAttention reinstall
because only the filename includes the ABI suffix. The check compares the installed version and URL
to the lock separately. Documented `uv run --no-sync` after the initial locked sync.

All 14 CPU tests passed across the two methods and shared scripts. ShellCheck, shfmt and Ruff checks
passed. No training, GPU inference, uploads or cluster jobs were launched. See the
[backlog](../TODO.md) for differences from the paper.

### 2026-12-21 — Shared launcher

`scripts/method-env.sh` loads repository settings, puts each fork first on the import path, and names
run directories by method. Mirroring is opt-in after a successful stage. The verl checkpoints lack
the marker used by the TreeRL periodic watcher. Four CPU tests passed with a local stub for storage,
including failure propagation and dry runs. Included both `verl/models/` packages in Git's visible files.

### 2026-12-21 — Scope

Reviewed Sections 3–4 and Appendices A–D of the repository PDF and the existing layout. The paper uses
IID16 and native Tree16 validation on each pair. TreePO uses math tasks and Tree-GRPO uses HotpotQA.
The existing TreeRL greedy and Tree30 evaluation stays separate.
