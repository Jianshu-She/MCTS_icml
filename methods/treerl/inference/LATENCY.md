# Reproducing the latency comparison

For the project ID and IID6 settings from job 24183, see [local Slurm notes](../../../docs/slurm.local.md) in this workspace. Git excludes this personal configuration.

Run from the repo root with the local Python 3.12 environment and vLLM 0.8.5.
Set `PROJECT_ID` to an authorized Slurm project and `TREE_MODEL`, `DAPO_MODEL`,
and `GREEDY_MODEL` to local checkpoint folders. Confirm the greedy policy separately.
The repo's 1.5B weights are useful for smoke tests only. The 7B chain arm from
the same project uses REINFORCE, so it cannot establish the DAPO baseline.

## Tree6 on one H200 per checkpoint

For the web interface select one of these scripts and use
`/home/Qirong.Ho/timur.aisin/MCTS_icml/outputs/` as the output folder.
Each requests 8 CPUs, 64 GB of RAM and one H200, and runs all 500 questions.

| Script | TreeRL checkpoint | Cap | Min-p | Time limit |
| --- | --- | ---: | ---: | ---: |
| `inference/tree6-1.5b.sbatch` | seed 45, step 50 | 1024 | 0 | 4 hours |
| `inference/tree6-7b.sbatch` | seed 45, step 60 | 2048 | 0.05 | 4 hours |

The 1.5B run matches the sampler and cap of IID6 job 24183. The 7B run
uses the [published 7B TreeRL checkpoint](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-7b-instruct/tree/5297abe001fec447d6ca4aeefd8caa1f0e506825/seed45/tree_step60)
and its documented Tree30 sampler. Its identity with the policy used for
Table A is unconfirmed. Both launchers assume two roots with one fork and
two additional branches per root, then vote over all six responses.
Each writes `tree6.md`, `tree6.jsonl` and `config.json` under
`outputs/tree6-<size>-<jobid>/`.

## Single Slurm job

From the repo root, use the registered project ID in `PROJECT_ID`. The short
test uses the local 1.5B TreeRL model for all rows and two questions.

```bash
sbatch --comment="$PROJECT_ID" --time=00:15:00 inference/table_a.sbatch --smoke
sbatch --comment="$PROJECT_ID" inference/table_a.sbatch "$TREE_MODEL" "$DAPO_MODEL" "$GREEDY_MODEL"
```

Omitting the third checkpoint uses TreeRL for greedy. The full job requests
48 hours on one H200, running each procedure in a fresh process. It passes
the dynamic1 threshold to dynamic6. Override defaults via exported CAP, SEED
or THRESHOLD. The Slurm log is `outputs/table-a-<jobid>.log`. After each procedure,
`outputs/table-a-<jobid>/table-a.md` is updated. Each procedure has its
own subdirectory containing config.json and the per-question JSONL file.

## Separate GPU jobs

Each job requests one H200. Use a new output directory for each run.
First test the real model with a short cap and inspect the Slurm log.

```bash
sbatch --comment="$PROJECT_ID" --time=00:15:00 inference/latency.sbatch \
  --model "$TREE_MODEL" --out outputs/latency/smoke --limit 2 --cap 128 \
  --calibration-size 2 --procedures greedy iid6 tree6 tree30 dynamic1 dynamic6
```

After confirming the settings, run one procedure per job to isolate cache and RNG state.
These jobs consume substantial GPU time. Multiplying the six reference medians by
500 gives roughly 25 GPU-hours before initialization and calibration. Actual runtime
depends on the latency distributions.

```bash
for proc in greedy iid6 tree6 tree30 dynamic1 dynamic6; do
  model=$TREE_MODEL
  if [ "$proc" = iid6 ]; then model=$DAPO_MODEL; fi
  if [ "$proc" = greedy ]; then model=$GREEDY_MODEL; fi
  sbatch --comment="$PROJECT_ID" inference/latency.sbatch \
    --model "$model" --out "outputs/latency/$proc" --procedures "$proc"
done
```

After completion, generate a Markdown report with custom deadlines in seconds.

```bash
.venv/bin/python inference/latency_report.py outputs/latency/{greedy,iid6,tree6,tree30,dynamic1,dynamic6} \
  --deadlines 15 20 25 30 60 90
```

## Measurement and assumptions

* The engine uses vLLM V0, BF16, CUDA graphs, synchronous output processing and prefix caching.
  Each procedure starts with a cleared prefix cache. Requests from different questions never overlap.
  Wall time includes chat templating, tokenization, generation, detokenization, answer extraction
  and voting. CUDA is synchronized around each measurement. Model loading, calibration, grading
  against gold and disk writes are excluded.
* The report gives mean generated tokens and median per-question latency. Tokens include discarded
  alternatives and exclude prompt/prefix replay. Deadline accuracy divides answers correct and
  delivered on time by all questions. Deadlines are applied after decoding, with no early return.
* Tree30 uses the repo's EPTree M6 N2 L1 T2. Tree6 assumes two roots, one fork per root and two
  children per fork. Use `--tree6 3 1 1` for a three-root variant. IID6 draws six samples in one request.
* Dynamic decoding uses single-token engine steps. The original segment competes with two new
  continuations from immediately before the triggering token. Each stops at a blank line, EOS or
  the response cap. The highest mean token log-probability wins. The same trajectory can fork again
  after selection. Six trajectories progress concurrently without a shared round barrier.
* Without `--threshold`, calibration uses the median negative log-probability at the top two
  eligible EPTree split positions from one sampled root on each of 32 seeded training examples.
  This estimates the threshold from training prompts. The original training traces are unavailable.
  Check both dynamic runs' config.json files for identical thresholds or pass the same explicit value.
* Unconfirmed defaults are seed 20250906, temperature 1.2, top-p 0.95, prompt cap 1024,
  response cap 8192 and two alternatives. The model needs enough context for both caps.
  The benchmark retains the repository's voting and grader, including the LaTeX issue in README.md.
* A single 500-question pass only yields multiples of 0.2 percentage points.
  Confirm the original subset or averaging rule before comparing decimals. Each run stores
  configuration and per-question JSONL. The report displays seeds separately.

For CPU logic tests run `.venv/bin/python inference/test_latency.py`. These use scripted outputs
and cannot validate actual GPU scheduling or wall-clock performance.

## 7B proxy comparison for the latency study

Run `inference/tree6-7b.sbatch` and `inference/iid6-dapo-7b.sbatch` separately.
The IID6 launcher uses [DAPO-MATH-step200-cbs-sweep-512-64](https://huggingface.co/Jianshu001/DAPO-MATH-step200-cbs-sweep-512-64/tree/7b646a784291e5f226ae4d4c180f9093ae0f1b40).
This public update-200 checkpoint is a provisional baseline. The supplied
paper does not identify the DAPO variant for the later latency study.
The two jobs use different training runs and have identical encoded
prompts on all 500 questions. Both use temperature 1.2, top-p 0.95,
min-p 0.05, a 2,048-token cap and seed 20250906.

The supplied PDF, *Is Tree RL Losing to Standard RL?*, distinguishes
three settings relevant here.

* Section 3 (p. 5) and Table 5 (p. 14) use TreePO at 7B in the deployment
  study, with MATH-4.5K, temperature 0.7, an 8K budget and three seeds.
  The requested latency study uses TreeRL at 7B on MATH500. The proxy
  runs cannot establish an exact reproduction of either experiment.
* Appendix D, Table 6 (p. 15) confirms TreeRL M2/N1/T2/L1 at deployment.
  The 7B TreePO segment sampler follows a different algorithm.
* Appendix A (p. 12, lines 639–644) describes 1,000 bootstrap votes per
  question. To add this estimate to the direct vote, run from the repo
  root after both jobs finish, replacing the IDs with their output paths.

```bash
.venv/bin/python inference/latency_report.py --combined --bootstrap \
  "outputs/tree6-7b-$TREE_JOB" "outputs/iid6-dapo-7b-$DAPO_JOB"
```

The optional estimator draws six candidate answers with replacement per
trial. It ignores empty votes, counts all-empty trials as incorrect and
breaks ties by first occurrence in the draw since the PDF does not give
the tie rule. It runs offline. The deadline metrics and latency columns
always refer to the original single vote.

### Continuing a stopped 7B run

Each 7B launcher requests four hours. The evaluator flushes one JSONL row per
finished question. To continue after a timeout, use the matching launcher
with the previous output directory. For example, after Tree6 stops:

```bash
RESUME_FROM=outputs/tree6-7b-24296 sbatch --comment="$PROJECT_ID" inference/tree6-7b.sbatch
```

For IID6 use `RESUME_FROM=outputs/iid6-dapo-7b-24297` and
`inference/iid6-dapo-7b.sbatch`. The new job copies completed rows into a
fresh output directory and restarts the first unfinished question. It
checks the run settings and question IDs. The random generator and prefix
cache start fresh, so later samples can differ from an uninterrupted run.
