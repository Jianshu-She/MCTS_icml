---
status: done
parent:
depends-on: []
updated: 2026-12-22
---

# Per-method layout with uv environments

**Outcome** — Merged the per-method layout into `ta-dev` and verified the locked
TreeRL environment on A100 and H200. Commit `4929f22` removed the root
`requirements.txt` on December 21. See the merge entry below.

## Problem

The repository mixed TreeRL code, shared data and results at the root, used an unpinned `requirements.txt`, and
could not train: `openrlhf/models` was never committed. Baselines from other papers (TreePO, Tree-GRPO) each ship
their own copy of an RL framework (verl), so they cannot share one Python environment.

## What we did

- `methods/treerl/`: everything TreeRL-based (`openrlhf/`, `training/`, `inference/`, `configs/`, `qwen7b/`,
  `results/`), moved with `git mv`. `methods/treerl/datasets` is a symlink to the shared `datasets/`, so scripts
  that `cd` into the method folder keep their relative paths.
- `methods/treerl/pyproject.toml` + `uv.lock`: Python 3.12, direct dependencies pinned to the `mcts` conda env,
  `vllm` Linux-only, `package = false`. No `environments` limit: the lock covers every platform; it installs on
  Linux x86_64 and Apple-silicon macOS (torch or vllm have no builds for Intel Mac or Linux ARM).
- `methods/treerl/UPSTREAM.md`: source commit and local changes.
- `common/` (`mcts-common`): package skeleton for shared code, installed into the TreeRL env as an editable path
  dependency. Empty for now.
- `openrlhf/models/` restored from TreeRL `63ea99e`, with the `HfDeepSpeedConfig` import fixed for transformers
  4.51.1. `.gitignore` re-includes it.
- Formatting: `ruff.toml` at the root (line length 120; copied TreeRL code excluded), `ruff check --select I --fix .`
  (import order; `openrlhf` counted as first-party) then `ruff format .`; shell
  scripts with `shfmt -i 2 -ci -bn`. ruff 0.17.8, shfmt 3.15.0 (`shfmt-py`), shellcheck 0.12.0 (`shellcheck-py`) and
  huggingface_hub 2.8.0 (`hf`, for buckets) are uv tools (`uv tool install ...`), on `PATH` via `~/ta/.local/bin`. The long command lines in
  `training/train.sh`, `qwen7b/training/train.sh`, `inference/eval_run.sh`, `qwen7b/eval/eval.sh` and
  `training/slurm_seed.sbatch` (now `training/tree-vs-chain-1.5b.sbatch`) were rewritten as one-flag-per-line bash arrays.

- Settings: `.env` at the repository root (git-ignored; `.env.example` documents it), read by
  `scripts/load-env.sh` without overriding variables already set. `OUTPUT_ROOT` (outputs in `$OUTPUT_ROOT/treerl`,
  default `methods/treerl/outputs`), `WANDB_PROJECT`/`WANDB_ENTITY`, `HF_BUCKET`.
- When `WANDB_PROJECT` is set, `training/train-1.5b.sh` logs `training-seed<S>_<arm>`
  with a fixed ID per output folder. Training and inference use separate job types
  in the same [model, method and GPU group](../knowledge/results.md#wb-checkpoint-logging).
- Bucket: `training/sync_outputs.sh <run_dir> <hf://buckets/...> [--watch]` runs `hf sync`, skipping checkpoints
  without `checkpoint_complete.json` and DeepSpeed states, never deleting. `train-1.5b.sh` runs it every 10 min and
  once at exit (also on failure); `training/tree-vs-chain-1.5b.sbatch` syncs again after evaluation. Layout
  `$HF_BUCKET/treerl/<run>`.
- Script names say the model: `training/train-1.5b.sh`, `inference/eval-1.5b.sh`, `inference/iid6-1.5b.sbatch`,
  `qwen7b/training/train-7b.sh`, `qwen7b/eval/eval-7b.sh`, `training/tree-vs-chain-1.5b.sbatch`.

### Decisions

- **Layout A: one repository, one uv project per method, shared `common/`** (user). Rejected: porting every method
  into one trainer (B), separate repositories (C).
- **Upstream code is copied in, not added as submodules** (agent, agreed by user): edits are ordinary commits, one
  commit hash describes a run.
- **No `environments` in `[tool.uv]`** (user, 2026-12-21): shorter `pyproject.toml`; unsupported platforms fail at
  `uv sync` instead of at `uv lock`.
- **Pin to the `mcts` env versions** (user). Exact transitive versions live only in `uv.lock`; `pyproject.toml`
  stays short (user, rejecting a 198-line `constraint-dependencies` list).
- **Keep `requirements.txt` until the env is verified, then delete it** (user).
- **Machine settings in a git-ignored `.env`, no symlinks** (user): `/nfs-stor` does not exist on every cluster.
- **Bucket `hf://buckets/timur-aisin/MCTS`, layout `treerl/<run>`; keep local checkpoints** (user). wandb entity
  `timur-aisin-mbzuai`, project `mcts-icml` (agent: the account's default entity, project name chosen).
- **`hf` from a uv tool, not the training env** (agent, user agreed): buckets need huggingface_hub >= 2, while
  transformers 4.51.1 and tokenizers 0.21.4 require < 1.0.
- **Do not reformat copied TreeRL code** (agent): keeps diffs against upstream readable and the 7B patch applying.
- **deepspeed is built without torch in its build env** (agent): matches how the `mcts` copy was built
  (`accelerator_name='cpu'`, no prebuilt ops).

## Next steps

None pending. The [1.5B TreeRL run record](treerl-1.5b.md) covers the subsequent
training, calibration and checkpoint evaluations. The [A100 run record](treerl-a100.md)
covers the CIAI training follow-up.

## History

### 2026-12-22 — Enabled root and branch traces in the 100-update launcher

Pulled `ea080af` with the collector from `9cf98e8`. Resolved the launcher comment conflict
and kept the local checkpoint interval and evaluation hooks. The user requested H200-style
statistics. The A100 launcher now exports `SAVE_BRANCH_TRACES=1` for offline calibration.
The checkpoint evaluations still use greedy and Tree30. The snapshot, commit and diff are
under `outputs/treerl-1.5b-a100-ea080af/`. The previous job snapshot is unchanged.
ShellCheck, input hashes, stubbed training and evaluation submissions, and an isolated
writer check with synthetic nodes for two ranks passed. No GPU job was submitted.

### 2026-12-22 — Training paused pending H200 branching statistics

The user requested the H200 branching statistics and asked to keep training paused.
At 16:52 Dubai time job 514518 was absent from the queue. Slurm returned an invalid
job ID and its accounting database was unavailable. Neither the Slurm log nor the
training output directory was present. The reason is unknown. No replacement was
submitted. Pulling `ta-dev` and fetching the other origin branches found no updates
to the training collector. The local snapshot still has the original logging.

### 2026-12-22 — Submitted one four-A100 allocation for the full 1.5B run

The user replaced the three-update pilot with single-GPU checks followed by one 100-update
TreeRL run and separate one-GPU evaluations at updates 50 and 100. Slurm accepted job 514518
on the long partition, pending resources at submission. No training results yet.

The agent kept seed 45 and the H200 training settings, including two actors, one reference
and one vLLM engine at 0.9. The periodic save interval changes from 10 to 50. The trainer
also writes its standard final model. Across the two machines, hardware, environment and
save cadence may all affect wall time. The H200 base model's exact revision is unverified.

Slurm rejected an initial script with monitoring commands during validation. The revised
`training/tree-100-1.5b.sbatch` runs training in the foreground. After rank zero closes the
completion marker, the opt-in hook `training/submit-eval-1.5b.sh` submits
`inference/eval-step-1.5b.sbatch` for that checkpoint. Missing submissions are retried at
training exit. ShellCheck, shfmt, uv pip check and Slurm test-only checks passed. The
isolated save method with stubbed training and Slurm covered incomplete checkpoints, retry,
deduplication and training failure. The evaluation validator passed on prior MATH500 results.

Run at `091c07d` plus `outputs/treerl-1.5b-a100-514476/git.diff`. This folder holds the
fixed source and data in `code/`, hashes in `inputs.sha256`, `submit.sh` and the Slurm log.
Single training seed 45 on `datasets/train/minimal_1600.jsonl`, Qwen2.5-Math-1.5B-Instruct
revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`, locked TreeRL uv environment,
Spack CUDA 12.4, 32 CPUs, 128 GiB RAM, 24-hour limit. Evaluation seed 20250906 on
`datasets/eval/minimal_math500.jsonl`. Output directory
`$OUTPUT_ROOT/treerl/seed45_tree_a100_514518`. Expected W&B ID `seed45_tree_a100_514518-2957279899`.

### 2026-12-22 — Checked the actor and rollout engine separately on one A100

Debug checks on Slurm 514476, commit `091c07d`, scripts and logs in
`outputs/treerl-1.5b-a100-514476/`. Ray/vLLM generated six completions at 0.90 memory
utilization. CUDA 12.0 rejected GCC 13 when compiling FusedAdam. Resolved by using the
cluster's existing Spack CUDA 12.4 toolkit with the same TreeRL environment. A disposable
one-rank BF16 ZeRO-2 actor with gradient checkpointing completed a synthetic 1,024-token
forward, backward and optimizer step (28.77 GiB peak PyTorch allocation). Cross-GPU weight
broadcast and joint training require the four-GPU job.

### 2026-12-22 — Selected A100 40 GB for the training pilot

The user chose A100 training as the next action. The existing A100 checks covered inference.
At that time, the training pilot was pending.

### 2026-12-21 — Published H200 results and compared both GPUs

The user requested an H200 W&B artifact. Run [quskj0lr](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/quskj0lr)
logged eight scores and `math500-env-check-h200-seed45-step50:v0` in `timur-aisin-mbzuai/mcts-icml`.
All 40 files matched the local payload byte for byte after a fresh download. The artifact includes
the H200 jobs 24308, 24309 and 25131 and the separate paired logits diagnostic.

Downloaded the A100 artifact from run `pgzfndnc` (digest `ae0a7fa7042972293e0b649afa993487`).
For both A100 checkpoints, the original and uv prediction files matched byte for byte.
Compared the full uv runs from jobs 511134 and 25131 by ID, checking questions, gold answers
and decoding settings. See the [comparison](../knowledge/results.md#h200-nvl-versus-a100-sxm4-40gb).
The A100 artifact contains no logits. Local scripts and `gpu-comparison.json` are in
`outputs/env-check-25131/wandb-export/`. No new inference.

### 2026-12-21 — Merged the uv layout into ta-dev

The user requested the merge and removal of the root `requirements.txt` after the H200 checks.
Fast-forwarded `ta-dev` from `53180dc` to `04fdd75` and removed the merged local `feat/layout-uv`
branch. The legacy dependency list remains available at `04fdd75:requirements.txt`. The comparison
ran on H200 NVL hardware. No H100 run was performed.

After removing the file, `uv lock --check`, `uv sync --locked --check` and `uv pip check` passed for
`methods/treerl`. All eight inference tests passed.

### 2026-12-21 — Compared 1.5B logits and outputs on the same H200

The user requested a direct check of logits and outputs and approved 500 greedy questions and
Tree30 on questions 471–500 for each checkpoint. The last 30 include every earlier difference.
Each fresh pair used the original root `.venv` as baseline and changed only to the locked uv
environment. The shorter Tree30 batch changes the sampling sequence relative to the full benchmark.
The historical files lack logits, so this check cannot recover the earlier 4–4 tie scores.

The agent recorded a BLAKE3 digest of the 151,936 raw BF16 logits per generated token before
masking or sampling. The comparison aligns each request by its prompt and generated token prefix.
It omits vLLM steps beyond the returned sequence. It also compares the actual first-token logit
vectors for all 31 requests per checkpoint on `test/precalculus/1082.json`. The diagnostic skips
the discarded continuations used only for budget accounting after answer generation.

All 1,238,487 full-vector fingerprints matched, as did all 62 directly saved first-token vectors.
The 1,000 greedy completions and 1,800 Tree30 candidate paths matched across environments, including
token IDs, response texts, Tree30 token log probabilities, path scores, votes and grades. All greedy
response texts also matched their respective full benchmark runs.

| Checkpoint | Greedy vectors | Root vectors | Branch vectors | Mismatches |
| --- | ---: | ---: | ---: | ---: |
| Chain | 264,743 | 105,756 | 245,607 | 0 |
| Tree | 266,960 | 106,066 | 249,355 | 0 |

On `test/precalculus/1082.json`, both chain-trained runs tied 5–5. The mean log probability for `8/15` was
−0.05800015 versus −0.06107013 for the other cluster. Both chose the correct answer.

Run at `04fdd75` with `git.diff` and the diagnostic scripts in `outputs/env-check-25131/logits/`.
Slurm 25131, one H200 NVL, BF16, vLLM 0.8.5 V0. Training seed 45, update 50, single evaluation
seed 20250906, `datasets/eval/minimal_math500.jsonl`. See `capture.py` and `run.sh` for settings,
`compare.py` for paired comparisons and `votes.py` for reconstruction from token log probabilities.

### 2026-12-21 — Repeated 1.5B inference in uv on an H200 NVL

Baseline from jobs 24308 and 24309. The change was the Python environment. The user approved both
checkpoints in uv with the same single evaluation seed. The 20 checkpoint files matched the saved
Hugging Face metadata for `Jianshu001/tree-vs-chain-qwen2.5-math-1.5b` revision `2039684`.
Each vLLM engine logged the same settings as its baseline. See the [score comparison](../knowledge/results.md#h200-nvl-with-the-locked-uv-environment).

| Training | Decoding | Saved | uv | Changed response texts | Changed answers | Changed grades |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tree | Greedy | 351 | 351 | 0 | 0 | 0 |
| Tree | Tree30 | 387 | 387 | 1 | 0 | 0 |
| Chain | Greedy | 357 | 357 | 0 | 0 | 0 |
| Chain | Tree30 | 377 | 376 | 12 | 3 | 1 |

All 6,000 extracted root answers matched. The 74 changed branch answers out of 24,000 were confined
to questions 471–500 in input order. One tree-trained Tree30 response changed on
`test/intermediate_algebra/1930.json`. Candidates 8 and
9 differed. The repository grader groups the new fragment `1 =` with `1`, raising the winning count
from 13 to 14. Both runs chose `1` and were graded incorrect.

Chain-trained Tree30 generated 923 fewer tokens across the 500 questions. Each question still had
30 candidates and an exactly matched flat token charge. On `test/precalculus/1082.json`, the correct
answer `8/15` had four votes in both runs. A cluster of incomplete answers mentioning `15/17` rose
from three votes to four and won the tie in uv. The two other changed winners on
`test/intermediate_algebra/1350.json` and `test/intermediate_algebra/1930.json` remained incorrect.
Both environments reproduced every grade and winning vote count on both sets of saved predictions.
This comparison cannot distinguish environment effects on generation from run-to-run variation.

Run at `04fdd75` with a clean tracked tree at launch. Training seed 45, update 50, evaluation seed
20250906, `datasets/eval/minimal_math500.jsonl`, BF16, vLLM V0, `methods/treerl/uv.lock`.
Slurm 25131, one H200 NVL. Local files in `outputs/env-check-25131/` include `run.sh`, `git.diff`,
`sha256sums`, package lists, logs and `uv/<arm>/step_050/`. The two graders produced identical
`comparison.json` and `comparison-original-grader.json`. Run `differences.py` from the repository
root to regenerate the two per-question difference reports.

### 2026-12-21 — Checked the locked environment against saved H200 predictions

The user chose a fresh uv evaluation of both 1.5B checkpoints against the [saved H200 runs](readme-1.5b.md).
The allocated GPU is an H200 NVL. The agent used the committed evaluator directly from the repository root.
`methods/treerl/inference/readme-1.5b.sbatch` still assumes the old locations of the environment, evaluator
and reference labels. The evaluator, tree node and grader have identical Python syntax trees at `19f36b5`
and `04fdd75`. The original jobs did not archive their exact source diff.

Synced `methods/treerl/.venv` with uv 0.13.16 and Python 3.12.16. The lock check, dependency check, all
eight inference tests and evaluator import passed. The original root environment matches its saved
`.venv/installed.txt`. Of 212 packages in both environments, 17 differ in version, including NumPy
(1.26.4 to 2.2.6) and CuPy (13.6.0 to 14.2.0). Both have torch 2.6.0, vLLM 0.8.5,
transformers 4.51.1 and math-verify 0.9.0.

Both environments reproduced the 2,000 saved grades and 1,000 Tree30 winning vote counts. All IDs,
question texts, gold answers, 30-candidate counts and token budgets checked out. The saved winners
were among the leaders in all 23 tied votes (11 tree, 12 chain). The files omit candidate log
probabilities, so the tie-breaking calculation could not be replayed from them.

Run at `04fdd75` using `outputs/env-check-25131/verify.py` in each environment on jobs 24308 and 24309.
Single seed 20250906, training seed 45, update 50, `datasets/eval/minimal_math500.jsonl`.
The two reports `audit-original.json` and `audit-uv.json` in `outputs/env-check-25131/` are identical.

### 2026-12-21: uv env vs `mcts` env, full MATH500, same checkpoints, A100

Baseline: original `mcts` conda env plus an IPython-only overlay (14 packages `mcts` lacks, installed with `--no-deps`
into `/nfs-stor/qirong.ho/ta/outputs/env-check-511134/ipython-overlay`; TreeRL imports IPython at load time). Change:
uv env. Single run each, 500 questions, seed 45 update 50 checkpoints:

| Checkpoint | Mode | uv | `mcts` | Questions changed | Identical response text |
| --- | --- | ---: | ---: | ---: | ---: |
| Tree | Greedy | 355 | 355 | 0 | 500/500 |
| Tree | Tree30 | 380 | 380 | 0 | not compared |
| Chain | Greedy | 359 | 359 | 0 | 500/500 |
| Chain | Tree30 | 375 | 375 | 0 | 500/500 |

Tree − chain on A100: greedy −4, Tree30 +5 (README, external: −6, +9). Against the published labels (external) on
A100: chain greedy 359 vs 357 (22 changed), Tree30 375 vs 377 (30 changed).
Run: commit 53180dc (diff saved as `git.diff` in each output folder) · data `datasets/eval/minimal_math500.jsonl` ·
seed 20250906 · envs `methods/treerl/uv.lock` and `mcts` (`packages.txt` in the `mcts` folders) · jobs 511134 (gpu-16)
and 511343 (gpu-58, tree in `mcts`), A100-SXM4-40GB · raw outputs `/nfs-stor/qirong.ho/ta/outputs/env-check-511134/`
`{full500,tree500-mcts,chain500-mcts,chain500-uv}/`

Uploaded to wandb: run https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/pgzfndnc (results table), artifact
`math500-env-check-seed45-step50` (predictions, summaries, git diffs, package lists for the four runs).

State: uv env reproduces the `mcts` env exactly on both checkpoints.

### 2026-12-21: `environments` removed from `[tool.uv]`

Re-locked without it: 223 packages (was 225). Linux x86_64 versions unchanged; on macOS opentelemetry goes from
1.46.2 to the Linux version 1.26.0 (one version instead of a per-platform split); `colorama` (Windows) and
`httpx2-jsfetch` (emscripten) added. `uv sync --locked --dry-run` on gpu-16: no changes. Not checked: install on a Mac.

### 2026-12-21: Import sorting with ruff

Added ruff's `I` rules (isort) to `ruff.toml`, with `openrlhf` and `mcts_common` as first-party so they sort after
third-party packages and stay below the `sys.path.insert` lines. Re-sorted 7 import blocks in 6 files
(`inference/evaluate_checkpoint.py`, `inference/latency.py`, `qwen7b/eval/evaluate_m7.py`,
`qwen7b/grading/strict_grader.py`, `qwen7b/training/build_mathsys_view.py`, `qwen7b/analysis/plot_mismatch.py`).
Checked: unit tests 8/8; every changed module compiles and imports in the uv env (`build_mathsys_view.py` needs its
two model-path variables at import, as before); `evaluate_checkpoint.py --help` runs; `ruff check --select I` and
`ruff format --check` clean. Plain `ruff check .` reports 29 other findings (mostly SIM115) in our files; not fixed.

### 2026-12-21: Full MATH500 check of the uv env on an A100

Baseline: published per-question labels for seed 45 tree update 50 (`methods/treerl/results/math500/
per_question_correct.json`, external) and the 2026-12-17 H200 reproduction ([readme-1.5b](readme-1.5b.md): greedy 351,
0 labels changed; Tree30 387, 13 changed). Change: uv env, A100-SXM4-40GB. Result (single run, 500 questions):

| | uv env, A100 | Published | Questions with changed labels |
| --- | ---: | ---: | ---: |
| Greedy | 355 | 351 | 22 (+13 / −9) |
| Tree30 | 380 | 386 | 28 (+11 / −17) |

The old `.venv` used on 2026-12-17 recorded its packages in `outputs/a100-single-497267/packages.txt`: all 201
match the uv env except `pip` and `wheel`. The GPU type differs from the 2026-12-17 run (H200 there, A100 here).
Run: commit 53180dc (diff at `/nfs-stor/qirong.ho/ta/outputs/env-check-511134/full500/git.diff`) · data
`datasets/eval/minimal_math500.jsonl` · seed 20250906 · env `methods/treerl/uv.lock` · job 511134 · raw outputs
`/nfs-stor/qirong.ho/ta/outputs/env-check-511134/full500/tree/step_050/` · 2,503 s

State: env runs the full evaluation; same-hardware comparison (H200) not done.

### 2026-12-21: Settings file, wandb and bucket uploads; scripts renamed by model

- `CUDA_HOME` and `HF_HOME`: fixed in dotfiles `env.sh` (commit d8d43cc, pushed): `HF_HOME` unset (the shared
  account's `~/.bashrc` sets an unwritable one), `CUDA_HOME=/apps/local/nvidia/cuda-12.0` on ciai. Takes effect in
  new shells.
- Tested with stubs: without `.env`, `train-1.5b.sh` gives the original argv in all 4 arm/layout cases; with `.env`,
  outputs go to `$OUTPUT_ROOT/treerl/seed45_tree` and the wandb flags are added. Sync: training that succeeds exits
  0 after 3 syncs (2 periodic, 1 final); training that exits 3 still syncs and the script exits 3; no watcher is
  left running. The Slurm script runs both scripts with `uv run --locked` and syncs after evaluation.
- Real services: `uv run training/sync_outputs.sh` uploaded a test folder to `hf://buckets/timur-aisin/MCTS/_smoke/
  sync-test`: the completed checkpoint and the log went up, the one without a marker did not, and followed after
  its marker was written. A 3-step wandb run with the trainer's `wandb.init` arguments logged to
  https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/env-check-smoke-1.

Problems:
- **Problem:** `sync_outputs.sh` was created without the execute bit, so the watcher could not start.
  - Tried: `chmod +x`. Outcome: worked.
- **Problem:** stopping the watcher returned 143 from `wait`, which under `set -e` aborted the exit handler: no
  final sync, and the script exited 143 instead of training's status.
  - Tried: the handler saves the status, uses `set +e`, exits with the saved status; the watcher exits 0 on SIGTERM
    after any upload in progress. Outcome: worked (tests above).
- **Resolved:** 2026-12-21 (`CUDA_HOME`, unwritable `HF_HOME`): dotfiles `env.sh`.

### 2026-12-21: Linters as uv tools, shellcheck findings fixed

- ruff, shfmt (`shfmt-py`), shellcheck (`shellcheck-py`) and huggingface_hub 2.8.0 (`hf`) installed with
  `uv tool install`; `ruff.toml` names the plain command. Root `.shellcheckrc` disables SC1091 (run-time `source`).
- `training/slurm_seed.sbatch` renamed `training/tree-vs-chain-1.5b.sbatch` (user asked for a name that says which
  model it trains). Quoted its variables, `cd "$ROOT" || exit 1`, and the skip check now uses `UPDATES` (default 50)
  instead of a hard-coded update 50. With stubbed scripts the default run takes the same steps as the original;
  `UPDATES=100` retrains both arms; a failed `cd` exits 1.
- `qwen7b/setup_code.sh`: `cp -r` → `cp -R`; the 7B patch still applies. Ignore comments for two false alarms
  (`--prompt_data path,weight` in `training/train.sh`, `SUB=eval` in `qwen7b/eval/eval.sh`).
- `shellcheck` and `shfmt -l` report nothing on all shell scripts; `training/train.sh` and
  `qwen7b/training/train.sh` still produce identical argv in all 16 cases.

### 2026-12-21: Moved TreeRL into methods/treerl and built the uv environment

Change: layout and environment only; no training or evaluation code changed apart from the restored
`openrlhf/models` and formatting.

- `uv lock` resolved 225 packages for both platforms. `uv sync --locked` on gpu-16 (A100-SXM4-40GB): all 198
  packages of the `mcts` env at identical versions; additions are `ipython`, `matplotlib` and their dependencies.
- Every `openrlhf` module imports, `train_reinforce_ray.py --help` runs, 8/8 unit tests in `inference/test_*.py`
  pass (before and after formatting). The 7B patch applies (`patch --dry-run`).
- The rewritten shell scripts produce byte-identical commands and environment variables to the originals, checked
  with `python` replaced by an argument printer: 16 arm/layout/variant combinations of the two `train.sh`, 17 cases
  of `eval_run.sh` and `eval.sh`, and `slurm_seed.sbatch` with stubbed scripts.
- 20-question eval (`--limit 20`), seed 45 tree update 50, greedy + Tree30, uv env on one A100: greedy 14/20
  (published 13/20, one question differs: `test/precalculus/1199.json`), Tree30 14/20 (published 16/20, two
  differ). Published counts came from H200 runs.
Run: commit 53180dc (diff at `/nfs-stor/qirong.ho/ta/outputs/env-check-511134/git.diff`) · env
`methods/treerl/uv.lock` · job 511134 · raw outputs `/nfs-stor/qirong.ho/ta/outputs/env-check-511134/uv/`

Problems:
- **Problem:** `uv sync` failed building deepspeed: `CUDA_HOME does not exist` (its `setup.py` imports torch when
  torch is in the build env).
  - Tried: removed the torch build dependency.
  - Outcome: worked; the build matches the `mcts` copy.
- **Problem:** on GPU nodes `import deepspeed` fails with `CUDA_HOME does not exist`, in both the uv env and the
  `mcts` env.
  - Tried: `CUDA_HOME=/apps/local/nvidia/cuda-12.0`.
  - Outcome: worked.
- **Problem:** the restored `openrlhf/models` imported `transformers.deepspeed`, absent in transformers 4.51.1.
  - Tried: import from `transformers.integrations.deepspeed`.
  - Outcome: worked.
- **Problem:** the `mcts` env cannot run `evaluate_checkpoint.py`: `entropy_chain_local_manager.py` imports
  `IPython`, which `mcts` lacks. The 2026-12-17 reproduction used a local `.venv` that no longer exists, so no
  same-hardware comparison between old and new env is possible.
- **Problem:** the account's default `HF_HOME` (`/nfs-stor/qirong.ho/cache`) is not writable; runs used
  `HF_HOME=/home/qirong.ho/ta/.cache/huggingface`.

State: environment works for imports, tests and evaluation; training not yet run.
