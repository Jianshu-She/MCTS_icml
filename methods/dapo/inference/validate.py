"""MATH500 IID16 and Tree16, matching the seed-45 TreeRL evaluation."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from math_verifier import equivalent, extract_answer, is_correct

K = 16
DRAWS = 1000
BOOT_SEED = 42
# TreeRL restarts the same bootstrap draws for each question.
RESAMPLES = np.random.RandomState(BOOT_SEED).choice(K, size=(DRAWS, K), replace=True).tolist()
ENGINE = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,
    "seed": 20250906,
    "max_model_len": 4096,
    "max_num_batched_tokens": 32768,
    "enable_prefix_caching": True,
    "gpu_memory_utilization": 0.85,
}
IID = {"temperature": 1.2, "top_p": 0.95, "min_p": 0.0, "max_tokens": 1024, "min_tokens": 1}
TREE = {"m": 4, "n": 3, "t": 1, "l": 1, "node_max_tokens": 1024, "temperature": 1.2, "top_p": 0.95, "min_p": 0.0}


def vote(answers):
    if len(answers) != K:
        raise ValueError(f"Expected {K} answers")
    labels = []
    representatives = []
    for answer in answers:
        if not answer:
            labels.append(None)
            continue
        for i, other in enumerate(representatives):
            if equivalent(answer, other):
                labels.append(i)
                break
        else:
            labels.append(len(representatives))
            representatives.append(answer)

    # Same tie rule as TreePO calc_maj_val. Invalid answers abstain.
    winners = Counter()
    for indices in RESAMPLES:
        counts = Counter(labels[i] for i in indices if labels[i] is not None)
        if counts:
            winners[max(counts, key=counts.get)] += 1
    return representatives, labels, [winners[i] for i in range(len(representatives))]


def grade(answers, gold):
    reps, labels, wins = vote(answers)
    correct = [equivalent(a, gold) for a in reps]
    successes = sum(w for w, ok in zip(wins, correct, strict=True) if ok)
    return {
        "answers": answers,
        "clusters": labels,
        "representatives": reps,
        "correct": correct,
        "wins": wins,
        "empty_votes": DRAWS - sum(wins),
        "bootstrap_correct": successes,
        "maj_at_16": successes / DRAWS,
    }


def sample_iid(llm, tokenizer, prompts):
    from vllm import SamplingParams

    # Independent requests in question order, with a single engine RNG stream.
    requests = [{"prompt_token_ids": ids} for ids in prompts for _ in range(K)]
    params = SamplingParams(
        n=1,
        **IID,
        allowed_token_ids=list(range(len(tokenizer))),
        stop_token_ids=[tokenizer.eos_token_id],
        detokenize=False,
    )
    outputs = iter(llm.generate(requests, params, use_tqdm=True))
    for prompt in prompts:
        samples = []
        for _ in range(K):
            output = next(outputs)
            if not output.finished or list(output.prompt_token_ids) != prompt:
                raise ValueError("Incomplete or misordered vLLM response")
            (completion,) = output.outputs
            ids = completion.token_ids
            if not 0 < len(ids) <= IID["max_tokens"] or completion.finish_reason not in ("stop", "length"):
                raise ValueError("Unexpected IID16 completion")
            samples.append(
                {
                    "text": tokenizer.decode(ids, skip_special_tokens=True),
                    "tokens": len(ids),
                    "finish": completion.finish_reason,
                }
            )
        yield samples


def score(question, output, mode):
    gold = str(question["Answer"])
    if mode == "iid16":
        answers = [extract_answer(sample["text"]) for sample in output]
    else:
        answers = output["candidate_answers"]
        if output["generated_sequences"] != K or output["max_path_tokens"] > TREE["node_max_tokens"]:
            raise ValueError("Invalid Tree16 trajectory budget")
    result = grade(answers, gold)
    if mode == "tree16":
        result["tree"] = output
        result["trajectory_correct"] = [bool(a) and bool(is_correct(a, gold)) for a in answers]
    return dict(id=question["unique_id"], gold=gold, **result)


def main():
    import torch
    import vllm
    from evaluate_checkpoint import AutoTokenizer, encode_questions, read_jsonl, tree_inference, write_jsonl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tree16", "iid16"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.folder / "summary.json").read_text())
    model = summary["model"]
    rows = read_jsonl(args.dataset)
    if len(rows) != 500 or len({q["unique_id"] for q in rows}) != 500:
        raise ValueError("Expected the full MATH500 split")
    if vllm.__version__ != "0.8.5" or os.getenv("VLLM_USE_V1") != "0" or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU with vLLM 0.8.5 V0")
    dest = args.folder / args.mode
    dest.mkdir(exist_ok=True)
    engine = dict(ENGINE)
    if args.mode == "iid16":
        engine["max_num_seqs"] = 512
        llm = vllm.LLM(model=model, **engine)
        tokenizer = llm.get_tokenizer()
        outputs = list(sample_iid(llm, tokenizer, encode_questions(tokenizer, rows, 1024)))
        write_jsonl(
            dest / "samples.jsonl", [{"id": q["unique_id"], "samples": s} for q, s in zip(rows, outputs, strict=True)]
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        prompts = encode_questions(tokenizer, rows, 1024)
        llm = vllm.LLM(model=model, trust_remote_code=True, **engine)
        outputs = tree_inference(llm, tokenizer, prompts, allowed_token_ids=list(range(len(tokenizer))), **TREE)

    predictions = [score(q, out, args.mode) for q, out in zip(rows, outputs, strict=True)]
    config = {
        "model": model,
        "checkpoint_step": summary["step"],
        "eval_gpu": torch.cuda.get_device_name(),
        "vllm": vllm.__version__,
        "engine": engine,
        "sampling": IID if args.mode == "iid16" else TREE,
        "bootstrap_samples": DRAWS,
        "bootstrap_seed": BOOT_SEED,
        "k": K,
        "prompt_cap": 1024,
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    write_jsonl(dest / "predictions.jsonl", predictions)
    wins = sum(row["bootstrap_correct"] for row in predictions)
    metrics = {f"math500/{args.mode}_accuracy": wins / (len(rows) * DRAWS)}
    if args.mode == "tree16":
        metrics["math500/tree16_mean_at_16"] = sum(sum(row["trajectory_correct"]) for row in predictions) / (
            len(rows) * K
        )
    result = {
        "checkpoint_step": summary["step"],
        "num_examples": len(rows),
        "bootstrap_correct": wins,
        "metrics": metrics,
    }
    (dest / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
