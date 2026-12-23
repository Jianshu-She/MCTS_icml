"""Calibrate step-100 online_tree by the fraction of roots that fork."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

from calibrate_threshold import parse_root

SEED = 20250906
CAP = 1024
SOURCES = ("last10", "fresh50")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def peak(logprobs, mask):
    """A root forks iff a nonterminal, unmasked token has -log(p) > threshold."""
    if not logprobs or len(logprobs) != len(mask) or not all(map(math.isfinite, logprobs)):
        raise ValueError("Invalid root")
    return max((-lp for lp, masked in zip(logprobs[:-1], mask) if not masked), default=0.0)


def summarize(peaks):
    # Under a strict upper-tail test, the fifth percentile targets 95% of roots.
    fifth = quantiles(peaks, n=20, method="inclusive")[0]
    thresholds = {"p50": median(peaks), "p95": fifth}
    return {
        "roots": len(peaks),
        "mean_peak_nats": mean(peaks),
        "thresholds_nats": thresholds,
        "fork_rates": {key: mean(x > cutoff for x in peaks) for key, cutoff in thresholds.items()},
        "peak_surprisals_nats": peaks,
    }


def last_ten(training):
    receipt = json.loads((training / "wandb-traces/verified.json").read_text())["files"]
    prompts, counts, peaks, hashes = set(), Counter(), [], {}
    for rank in (0, 1):
        name = f"calibration/rank-{rank}.jsonl"
        path = training / name
        hashes[name] = sha(path)
        if hashes[name] != receipt[name]["sha256"]:
            raise ValueError(f"Training trace checksum mismatch for {name}")
        with path.open() as stream:
            for row in map(json.loads, stream):
                # Stored policy step is the number of updates *before* sampling.
                update = row["policy_step"] + 1
                if not 91 <= update <= 100:
                    continue
                if (row["temperature"], row["top_p"], row["cap"], len(row["trees"])) != (1.2, 0.95, CAP, 6):
                    raise ValueError("Unexpected training settings")
                prompts.add(row["prompt_id"])
                counts[rank, update] += 1
                for tree in row["trees"]:
                    root = parse_root(tree)
                    score = peak(tree["root_logprobs"], tree["root_mask"])
                    if score != (root.maxima[-1][0] if root.maxima else 0.0):
                        raise ValueError("Replay disagrees with eligible maximum")
                    peaks.append(score)
    if len(prompts) != 160 or len(counts) != 20 or set(counts.values()) != {8}:
        raise ValueError("Expected eight prompts per rank per update")
    return dict(updates=[91, 100], prompts=len(prompts), trace_sha256=hashes, **summarize(peaks))


def select_prompts(data):
    with data.open() as stream:
        train = [row["text"] for row in map(json.loads, stream)]
    if len(train) != len(set(train)) or len(train) != 1600:
        raise ValueError("Expected 1,600 distinct training prompts")
    return {i: train[i] for i in random.Random(SEED).sample(range(len(train)), 50)}


def fresh_roots(model, data, folder):
    from latency import LLM, SamplingParams, TreeNode, encode_questions, torch, vllm

    prompts = select_prompts(data)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU")
    llm = LLM(
        model=str(model),
        tensor_parallel_size=1,
        seed=SEED,
        dtype="bfloat16",
        enforce_eager=False,
        enable_prefix_caching=True,
        disable_async_output_proc=True,
        max_model_len=2 * CAP,
        max_seq_len_to_capture=2 * CAP,
        max_num_seqs=32,
        generation_config="vllm",
    )
    tok = llm.get_tokenizer()
    params = SamplingParams(
        n=6,
        temperature=1.2,
        top_p=0.95,
        min_p=0.0,
        max_tokens=CAP,
        min_tokens=1,
        logprobs=1,
        stop_token_ids=[tok.eos_token_id],
        skip_special_tokens=False,
        allowed_token_ids=sorted(set(tok.get_vocab().values())),
    )
    peaks = []
    with (folder / "roots.jsonl").open("x") as stream:
        for i, text in prompts.items():
            prompt = encode_questions(tok, [{"Question": text}], CAP)[0]
            (result,) = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)
            if len(result.outputs) != 6:
                raise ValueError("Expected six root completions")
            for j, output in enumerate(result.outputs):
                ids = list(output.token_ids)
                scores = [step[token].logprob for token, step in zip(ids, output.logprobs, strict=True)]
                node = TreeNode(j, 0, tok.decode, ids, scores, max_length=CAP)
                peaks.append(peak(scores, node.mask))
                row = {"prompt_index": i, "root": j, "token_ids": ids, "root_logprobs": scores, "root_mask": node.mask}
                print(json.dumps(row), file=stream)
            stream.flush()
            print(f"Collected {len(peaks)}/300 calibration roots", flush=True)
    return dict(
        prompts=len(prompts),
        prompt_indices=list(prompts),
        seed=SEED,
        dataset_sha256=sha(data),
        vllm=vllm.__version__,
        model=str(model),
        **summarize(peaks),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("training", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    if args.source == "last10":
        result = last_ten(args.training)
    else:
        result = fresh_roots(
            args.training / "ckpt/_actor_global_step100",
            args.training / "provenance/datasets/train/minimal_1600.jsonl",
            args.folder,
        )
    result.update(source=args.source, temperature=1.2, top_p=0.95, cap=CAP, roots_per_prompt=6)
    (args.folder / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(args.source, result["thresholds_nats"], result["fork_rates"])


if __name__ == "__main__":
    main()
