# TreeRL 14B on Jebel H200

**30 December 2026.** Both 14B attempts stopped during setup, before model loading.
The corrected trainer builds locally with GNU patch. GPU memory use, time per
update and the number of updates possible in eight hours remain unverified.

## Startup failures

| Attempt | Evidence | Resolution |
| --- | --- | --- |
| Slurm 28369 on `gpu77`, 2 s | Git reported `Host key verification failed` fetching the SSH remote. Both the job and its batch step showed `FAILED` despite exit code `0:0`. | Fetch the public branch over HTTPS from the compute node. The retry got through the fetch without changing the SSH configuration. |
| Retry at `f1371b8`, 51 s | The locked environment installed with Python 3.12.16. The trainer build then reported `1 out of 5 hunks FAILED -- saving rejects to file training/train_reinforce_ray.py.rej`. | Use [d400433](https://github.com/Jianshu-She/MCTS_icml/commit/d400433db8a457aed4b128462081bc5e8e0bd197). Older bundles or launchers pinned to `f1371b8` still contain the failing patch. |

GNU patch 2.7.6 reproduced the failure at hunk 3, line 159. Apple's patch
accepted it. With zero fuzz, GNU patch treated the three leading context
lines and one trailing line as an end-of-file constraint. The vLLM call
is in the middle of the file. The [fix](../methods/treerl/qwen7b/patches/treerl_7b.patch)
uses one context line on each side and corrects two other hunk offsets.
It keeps `-F0` and the same 9,216-token context. The build now prints the
files it patches and ends with `TreeRL trainer ready` on success.

At `d400433`, all 22 H200 CPU tests passed with GNU patch. Both patch tools
produced identical Python files. A simulated Slurm run checked the isolated
checkout and the smoke and full training arguments. To repeat the CPU tests
in a provisioned checkout on a workstation or compute node, use GNU patch
on `PATH` and run the following from the repository root.

```bash
cd methods/treerl &&
.venv/bin/python -B -m unittest discover -s qwen7b/training -p 'test_h200*.py' -v
```

## Training plan

The [earlier 1.5B run](agents/ta/work/treerl-1.5b.md) completed 100 updates in
5 h 11 min 34 s on four H200 NVLs. The 14B job shares one eight-hour allocation
between setup, a two-update smoke test and full training. The smoke test saves
and reloads its checkpoint. On success, full training starts from the original
weights with seed 45. The allocation allows up to 32 H200 GPU-hours. The
[50-credit pilot](../methods/treerl/qwen7b/PILOT.md) is a separate job.

| Setting | 14B run |
| --- | --- |
| Model | [Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/tree/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8), native template, profile `q14` |
| Data and schedule | 1,600 MATH train prompts, 16 per update, target 100 updates on the draft schedule |
| Rollouts | Tree30 (6, 2, 1, 2), up to 480 paths per update, temperature 1.2, top-p 0.95, min-p 0 |
| Length | 1,024 prompt tokens plus 8,192 response tokens, including shared prefixes |
| Optimization | LR 1.5e-6, KL 1e-4, BF16, ZeRO-2, gradient checkpointing, CPU Adam offload |
| Placement | Two GPUs each share an actor and reference rank. The other two each run one vLLM engine. |

This adapts the [TreeRL recipe](../methods/treerl/qwen7b/H200.md#what-the-paper-established).
The authors used their own SFT weights and included NuminaMath. The 100-update
target comes from the draft. The reported ablations do not establish an optimal
learning rate or KL coefficient for this run.

## Submit from the login node

Start with the existing `~/MCTS_icml` checkout from job 25210. GitHub access
is only needed on the compute node if the pinned commit is missing. The
compute node also needs Git, GNU patch, `uv`, CUDA with `nvcc`, and access to
the locked packages and model snapshot via caches or network.

- In the cluster `.env`, use literal unquoted values for `WANDB_PROJECT` and
  an absolute shared `OUTPUT_ROOT` outside the new worktree. Use existing
  W&B credentials or set `WANDB_MODE=offline`. For cached weights set
  `QWEN14B_INSTRUCT` to the snapshot directory.
- Set `TREERL_ACCOUNT` and `PROJECT_ID` in the submitting shell. Jebel takes
  the project ID as a separate `--comment`. Jobs 24183 and 25210 used the
  same comment. Check `sacct -nPX -j 25210 -o JobIDRaw,Account,Comment,SubmitLine`
  locally if needed. Keep these values in private notes such as the ignored
  `docs/slurm.local.md`.

Run this block once in Bash to submit **one training job**. It leaves the
current branch and remote unchanged and creates a detached worktree per job.

```bash
(
set -euo pipefail
cd "$HOME/MCTS_icml"
test -r .env
: "${TREERL_ACCOUNT:?Set the Slurm account}" "${PROJECT_ID:?Set the project comment}"
name=t14b-q14-100-45-d400433d
queued=$(squeue --me -h -n "$name" -o '%i')
if [[ -n $queued ]]; then echo "Already queued: $queued"; exit 1; fi

sbatch --account="$TREERL_ACCOUNT" --comment="$PROJECT_ID" --job-name="$name" <<'JOB'
#!/bin/bash
#SBATCH --partition=h200
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=512G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out

set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export PATH="$PWD/.venv/bin:$PATH"
export GIT_TERMINAL_PROMPT=0
rev=d400433db8a457aed4b128462081bc5e8e0bd197
run="$PWD/.worktrees/treerl-14b-$SLURM_JOB_ID"

if ! git cat-file -e "$rev^{commit}" 2>/dev/null; then
  timeout 120 git -c credential.helper= -c http.sslVerify=true fetch --no-tags --no-write-fetch-head \
    https://github.com/Jianshu-She/MCTS_icml.git refs/heads/feat/treerl-7b-h200
fi
git cat-file -e "$rev^{commit}"
git worktree add --detach "$run" "$rev"
install -m 600 .env "$run/.env"
cd "$run"
git log -1 --oneline
export SLURM_SUBMIT_DIR="$PWD"
exec bash methods/treerl/qwen7b/training/h200.sbatch q14 pair 100 45 "$rev"
JOB
)
```

## Check the result

Set `JOB_ID` to the numeric ID printed by `sbatch`. Inspect the state and
the batch log together, especially when the exit code looks successful.

```bash
sacct -j "${JOB_ID:?Set the job ID}" -o JobID,State,ExitCode,Elapsed,MaxRSS,NodeList
tail -n 100 "$HOME/MCTS_icml/slurm-$JOB_ID.out"
```

Look for `TreeRL trainer ready`, then `Verified 2 TreeRL updates`, then
`Verified 100 TreeRL updates`. Each phase writes its own directory under
`$OUTPUT_ROOT/treerl/tree14b-q14-8k-100-seed45-<smoke|full>-<jobid>/`.
A successful phase writes the pinned commit to `success`. If patching fails,
inspect `provenance/build/training/train_reinforce_ray.py.rej` in that phase.

Full training saves every 10 updates. A separate [MATH500 evaluation](../methods/treerl/qwen7b/H200.md#evaluate-after-training)
compares IID30 and Tree30 at updates 20, 40, 60, 80 and 100. Submit it separately
with profile `q14` from the same worktree, supplying the Jebel account and
project comment for both evaluation submissions. At `d400433` the evaluator
requires full training success at the same commit and a `checkpoint_complete.json`
for each selected step. A timed-out run does not qualify.
