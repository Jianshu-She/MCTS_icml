# Tree-GRPO on multi-hop QA

This directory runs the [released Tree-GRPO recipes](../../docs/agents/ta/knowledge/evaluation.md#tree-grpo)
for Qwen2.5-3B and evaluates merged checkpoints with greedy retrieval and exact-match grading.
Commands below assume the current directory is `methods/treegrpo`.

| Training arm | Agent paths per prompt | Learning rate warmup |
| --- | ---: | ---: |
| `tree` (Tree-GRPO) | 2 trees × 3 selected leaves = 6 | 28.5% |
| `chain` (GRPO) | 4 independent agents | 50% |

These are the upstream settings. Table 6 of the [validation-mismatch paper](../../49567_Is_Tree_RL_Losing_to_Sta.pdf)
specifies 16 paths. Its Tree-GRPO tree parameters and matched DAPO agent baseline still need to be established.
The standalone evaluator reports one greedy trajectory per question. It does not implement the paper's IID16 or
Tree16 evaluation.

## Environment and CPU checks

Use Linux x86-64 with CPython 3.12.16. GPU execution requires an NVIDIA driver compatible with PyTorch 2.6's
CUDA 12 build. The local `verl` fork and `search_r1` are loaded from this directory, alongside `../../common`.

```bash
uv sync --locked
uv run --no-sync python -m unittest discover -s tests -v
DRY_RUN=1 uv run --no-sync training/train-3b.sh tree tree-demo
DRY_RUN=1 uv run --no-sync training/train-3b.sh chain chain-demo
DRY_RUN=1 uv run --no-sync inference/eval-3b.sh /path/to/merged-model eval-demo
```

The dry runs print the commands without creating runs, starting workers, contacting retrieval or uploading files.
After syncing, use `--no-sync` to avoid reinstalling FlashAttention when uv compares the ABI suffix on the wheel
filename to the shorter installed version. The lockfile contains the wheel URL and SHA-256.

## Inputs

Set `DATA_DIR` to a directory containing `train.parquet` and `test.parquet`. It defaults to
`datasets/treegrpo` in the repository. Both files need a chat prompt, source name, ground truth and question
index in the Search-R1 format. For HotpotQA, set `FLASHRAG_DATASET` to a pinned local FlashRAG dataset snapshot
with the `hotpotqa` configuration and `question` and `golden_answers` fields. Use a fresh output directory.

```bash
export DATA_DIR=/path/to/prepared-hotpotqa
mkdir -p "$DATA_DIR"
uv run --no-sync python -m scripts.data_process.qa_search_train_merge \
  --dataset "$FLASHRAG_DATASET" --data_sources hotpotqa --local_dir "$DATA_DIR"
uv run --no-sync python -m scripts.data_process.qa_search_test_merge \
  --dataset "$FLASHRAG_DATASET" --data_sources hotpotqa --local_dir "$DATA_DIR"
```

The second command uses the test split if present, otherwise dev. Record the source revision and hashes of the
two Parquet files, model weights, index and corpus alongside each experiment.

Set `RETRIEVER_URL` to a Search-R1 retrieval endpoint, default `http://127.0.0.1:8000/retrieve`. To host one locally,
prepare a matching Wikipedia 2018 JSONL corpus and E5 FAISS index. The upstream `scripts/download.py` identifies the
corpus and two index parts. Concatenate the parts in order and decompress the corpus before use. Run the service
in a separate shell on the same node with dedicated GPU capacity. Set `INDEX`, `CORPUS`, and `E5_MODEL` to local
paths for the index, corpus and `intfloat/e5-base-v2` model.

```bash
uv sync --locked --extra retriever
uv run --no-sync python -m search_r1.search.retrieval_server \
  --index_path "$INDEX" --corpus_path "$CORPUS" --retriever_model "$E5_MODEL" --topk 3 --faiss_gpu
```

## Training and validation

Training starts when the training launcher runs without `DRY_RUN=1`. The default allocation is eight GPUs.
Set `GPUS_PER_NODE` to match the visible GPUs. The upstream batch sizes scale with this value. Use `BASE_MODEL`
for a pinned Qwen2.5-3B directory. Choose a unique run name for each arm. The name controls the output directory,
not the seed. Both upstream vLLM workers use seed 123 and the driver does not fix all RNGs.

The launchers read [repository settings](../../.env.example). Each writes to `$OUTPUT_ROOT/treegrpo/<run>`
or `outputs/<run>` by default. W&B tracking for training and HF mirroring after successful stages are opt-in.
`TOTAL_TRAINING_STEPS` maps directly to the upstream trainer setting, default 180. **The upstream final checkpoint
label can be one ahead of the completed update count.** Both trainers increment the step counter before the stop
check, so the default final save at step 180 can follow update 179. Verify completed updates from logs before
matching checkpoints.

Set `ACTOR` to a trusted local `<run>/ckpt/actor/global_step_<N>` directory and `MERGED` to a fresh model directory.

```bash
uv run --no-sync python -m scripts.merge_ckpt.model_merger merge \
  --backend fsdp --local_dir "$ACTOR" --target_dir "$MERGED"
uv run --no-sync inference/eval-3b.sh "$MERGED" eval-demo
```

Standalone validation uses only `test.parquet`, defaults to one GPU, and writes per-source scores and question count
to `summary.json` in the evaluation run directory. It creates rollout workers only and never calls `fit()`.
