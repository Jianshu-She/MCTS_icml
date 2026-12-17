"""Fixed-subset A100 inference benchmark. Each invocation loads a fresh engine."""

import argparse
import json
import os
import random
import time
from pathlib import Path
from statistics import median

os.environ["VLLM_USE_V1"] = "0"
import torch
import vllm
from evaluate_checkpoint import (
    LLM,
    GeneratedNode,
    SamplingParams,
    TreeNode,
    chosen_logprobs,
    encode_questions,
    equivalent,
    majority_vote,
    read_jsonl,
    tree_inference,
)

SEED = 20250906
DATA = Path("datasets/eval/minimal_math500.jsonl")


def measure(llm, tok, rows, method, sampling):
    stages = {}
    torch.cuda.synchronize()
    start = last = time.perf_counter()

    def mark(name):
        nonlocal last
        if name in ("roots", "branches", "generate", "vote"):
            torch.cuda.synchronize()
        now = time.perf_counter()
        stages[name] = now - last
        last = now

    prompts = encode_questions(tok, rows, 1024)
    mark("encode")
    if method == "tree6":
        votes = tree_inference(
            llm,
            tok,
            prompts,
            m=2,
            n=1,
            l=1,
            t=2,
            node_max_tokens=1024,
            mark=mark,
            **sampling,
        )
    else:
        params = SamplingParams(
            n=6,
            max_tokens=1024,
            logprobs=1,
            stop_token_ids=[tok.eos_token_id],
            **sampling,
        )
        mark("setup")
        requests = llm.generate(
            [{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False
        )
        mark("generate")
        votes = []
        for prompt, request in zip(prompts, requests, strict=True):
            nodes = []
            for i, output in enumerate(request.outputs):
                ids = list(output.token_ids)
                node = TreeNode(
                    i, 0, tok.decode, ids, chosen_logprobs(output), max_length=1024
                )
                nodes.append(GeneratedNode(node, len(ids), len(prompt), None))
            votes.append(
                dict(
                    majority_vote(nodes),
                    generated_sequences=len(nodes),
                    generated_tokens=sum(n.generated_tokens for n in nodes),
                )
            )
    mark("vote")
    elapsed = last - start
    for row, vote in zip(rows, votes, strict=True):
        if vote["generated_sequences"] != 6:
            raise RuntimeError("Incomplete vote")
        vote.update(
            question_id=row["unique_id"],
            correct=equivalent(vote["answer"], str(row["Answer"])),
        )
    return {"seconds": elapsed, "stages": stages, "predictions": votes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("method", choices=["iid6", "tree6"])
    parser.add_argument("batch", type=int, choices=[1, 2, 4, 8])
    args = parser.parse_args()
    b = args.batch
    dest = args.out / f"{args.method}-b{b}"
    dest.mkdir(parents=True, exist_ok=False)
    arm = "tree" if args.method == "tree6" else "chain"
    model = f"models/tree-vs-chain-qwen2.5-math-1.5b/seed45/{arm}_step50"
    *rows, warm = random.Random(SEED).sample(read_jsonl(DATA), 33)
    engine = {
        "model": model,
        "tensor_parallel_size": 1,
        "seed": SEED,
        "dtype": "bfloat16",
        "enforce_eager": False,
        "enable_prefix_caching": True,
        "disable_async_output_proc": True,
        "max_model_len": 2048,
        "max_seq_len_to_capture": 2048,
        "max_num_seqs": 32,
        "swap_space": 0,  # No CPU KV swap buffer in the 7600 MiB interactive allocation.
        "generation_config": "vllm",
    }
    llm = LLM(**engine)
    tok = llm.get_tokenizer()
    sampling = {"temperature": 1.2, "top_p": 0.95, "min_p": 0.0}
    config = {
        "method": args.method,
        "batch": b,
        "engine": engine,
        "sampling": sampling,
        "data": str(DATA),
        "ids": [r["unique_id"] for r in rows],
        "warmup": warm["unique_id"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "job": os.getenv("SLURM_JOB_ID"),
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    sampling["allowed_token_ids"] = sorted(set(tok.get_vocab().values()))
    measure(llm, tok, [warm], args.method, sampling)
    if not llm.llm_engine.reset_prefix_cache():
        raise RuntimeError("Cache reset failed")
    torch.cuda.reset_peak_memory_stats()
    batches = []
    with (dest / "batches.jsonl").open("x") as stream:
        for i in range(0, len(rows), b):
            result = measure(llm, tok, rows[i : i + b], args.method, sampling)
            print(json.dumps(result), file=stream, flush=True)
            batches.append(result)
            print(dest, i + b, round(result["seconds"], 3), flush=True)
    seconds = sum(r["seconds"] for r in batches)
    predictions = [v for r in batches for v in r["predictions"]]
    summary = {
        "total_s": seconds,
        "median_batch_s": median(r["seconds"] for r in batches),
        "qps": len(rows) / seconds,
        "tps": sum(v["generated_tokens"] for v in predictions) / seconds,
        "correct": sum(v["correct"] for v in predictions),
        "peak_torch_gib": torch.cuda.max_memory_allocated() / 2**30,
        "stages_s": {
            k: sum(r["stages"][k] for r in batches) for k in batches[0]["stages"]
        },
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
