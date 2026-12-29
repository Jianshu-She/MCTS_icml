"""Evaluate the same MATH500 questions with 30 independent or 30 EPTree trajectories."""

import hashlib
import json
import os
import sys
from collections import Counter
from itertools import batched
from pathlib import Path
from statistics import mean

import numpy as np
from h200 import Q, check_export

K = 30
CAP = 8192
PROMPT = 1024
DATA = Q / "data/math500.jsonl"
MODES = ("iid30", "tree30")
TREE = {"m": 6, "n": 2, "l": 1, "t": 2}
ENGINE = {
    "dtype": "bfloat16",
    "seed": 20250906,
    "max_model_len": PROMPT + CAP,
    "max_num_batched_tokens": 32768,
    "gpu_memory_utilization": 0.85,
    "enable_prefix_caching": True,
    "tensor_parallel_size": 1,
}
DRAWS = np.random.RandomState(42).choice(K, (1000, K), replace=True).tolist()
BATCH = 8


def score(answers, gold, equivalent):
    """Apply the draft's voting rule at k=30. Invalid responses abstain."""
    if len(answers) != K:
        raise ValueError(f"Expected {K} candidates, received {len(answers)}")
    labels, representatives = [], []
    for answer in answers:
        if not answer:
            labels.append(None)
            continue
        for i, representative in enumerate(representatives):
            if equivalent(answer, representative):
                labels.append(i)
                break
        else:
            labels.append(len(representatives))
            representatives.append(answer)
    wins = Counter()
    for draw in DRAWS:
        counts = Counter(labels[i] for i in draw if labels[i] is not None)
        if counts:
            wins[max(counts, key=counts.get)] += 1
    # The reference answer is used only after voting.
    correct = [bool(a) and bool(equivalent(a, gold)) for a in answers]
    successes = sum(wins[i] for i, a in enumerate(representatives) if equivalent(a, gold))
    return {
        "answers": answers,
        "trajectory_correct": correct,
        "mean_at_30": mean(correct),
        "maj_at_30": successes / len(DRAWS),
    }


def independent(llm, tokenizer, prompts, sampling):
    from evaluate_m7 import SamplingParams, extract_answer

    params = SamplingParams(
        n=1, max_tokens=CAP, min_tokens=1, stop_token_ids=[tokenizer.eos_token_id], detokenize=False, **sampling
    )
    requests = [ids for ids in prompts for _ in range(K)]
    outputs = llm.generate(prompt_token_ids=requests, sampling_params=params, use_tqdm=False)
    if len(outputs) != len(requests):
        raise ValueError("Missing IID completions")
    for prompt, group in zip(prompts, batched(outputs, K), strict=True):
        answers, lengths = [], []
        for request in group:
            (result,) = request.outputs
            if (
                not request.finished
                or list(request.prompt_token_ids) != prompt
                or result.finish_reason not in ("stop", "length")
            ):
                raise ValueError("Incomplete or misordered IID completion")
            ids = result.token_ids
            if not 0 < len(ids) <= CAP:
                raise ValueError("Invalid IID length")
            answers.append(extract_answer(tokenizer.decode(ids, skip_special_tokens=True)))
            lengths.append(len(ids))
        yield {
            "candidate_answers": answers,
            "generated_sequences": len(answers),
            "generated_tokens": sum(lengths),
            "max_path_tokens": max(lengths),
            "path_cap_hits": lengths.count(CAP),
        }


def generate(mode, model, rows, sampler, dest):
    import vllm
    from evaluate_m7 import encode_questions, equivalent, tree_inference

    if vllm.__version__ != "0.8.5" or os.environ["VLLM_USE_V1"] != "0":
        raise RuntimeError("Expected vLLM 0.8.5 V0")
    llm = vllm.LLM(model=str(model), **ENGINE)
    tokenizer = llm.get_tokenizer()
    sampling = dict(sampler, allowed_token_ids=list(range(len(tokenizer))))
    path = dest / f"{mode}.jsonl"
    temp = path.with_suffix(".partial")
    with temp.open("w") as stream:
        for batch in batched(rows, BATCH):
            prompts = encode_questions(tokenizer, batch, PROMPT)
            if mode == "iid30":
                outputs = independent(llm, tokenizer, prompts, sampling)
            else:
                outputs = tree_inference(llm, tokenizer, prompts, **TREE, node_max_tokens=CAP, **sampling)
            for row, output in zip(batch, outputs, strict=True):
                if output["generated_sequences"] != K or not 0 < output["max_path_tokens"] <= CAP:
                    raise ValueError(f"Invalid {mode} rollout for {row['unique_id']}")
                scores = score(output["candidate_answers"], row["Answer"], equivalent)
                record = dict(
                    id=row["unique_id"],
                    **scores,
                    generated_tokens=output["generated_tokens"],
                    path_cap_hits=output["path_cap_hits"],
                )
                print(json.dumps(record), file=stream)
            stream.flush()
    temp.replace(path)


def summarize(rows, dest):
    metrics = {}
    table = [[r["unique_id"]] for r in rows]
    columns = ["id"]
    for mode in MODES:
        records = [json.loads(line) for line in (dest / f"{mode}.jsonl").read_text().splitlines()]
        for row, record in zip(table, records, strict=True):
            if row[0] != record["id"] or len(record["answers"]) != K:
                raise ValueError(f"Mismatched {mode} results")
        for key in ["mean_at_30", "maj_at_30", "generated_tokens", "path_cap_hits"]:
            name = f"{mode}_{key}"
            columns.append(name)
            for row, record in zip(table, records, strict=True):
                row.append(record[key])
            metrics[f"math500/{name}"] = mean(record[key] for record in records)
    return metrics, columns, table


def report(out, dest, step, rows, config):
    import wandb

    metrics, columns, table = summarize(rows, dest)
    smoke = len(rows) == 2
    run_id = f"eval-{out.name}-{step}" + (f"-{dest.name}" if smoke else "")
    with wandb.init(
        entity=os.getenv("WANDB_ENTITY") or None,
        project=os.environ["WANDB_PROJECT"],
        id=run_id,
        name=f"inference-{out.name}-MATH500-step-{step:03}" + ("-smoke" if smoke else ""),
        group=config["training_group"],
        job_type="smoke" if smoke else "inference",
        config=config,
        settings=wandb.Settings(disable_git=True, save_code=False),
        resume="allow",
    ) as run:
        run.log({"checkpoint_step": step, **metrics, "math500_predictions": wandb.Table(columns=columns, data=table)})
        artifact = wandb.Artifact(run_id + "-math500", type="evaluation", metadata=config)
        for mode in MODES:
            artifact.add_file(str(dest / f"{mode}.jsonl"))
        run.log_artifact(artifact)
    if not any(p.stat().st_size for p in (dest / "wandb").glob(f"*/run-{run_id}.wandb")):
        raise ValueError("Missing local W&B record")
    (dest / "summary.json").write_text(json.dumps({"metrics": metrics, "config": config, "run_id": run_id}, indent=2))
    print(metrics)


def main(mode, out, dest, step, limit, profile, seed, train):
    import torch

    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name():
        raise ValueError("Expected one H200")
    model = out / f"ckpt/_actor_global_step{step}"
    check_export(model, step)
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    if limit not in (2, 500) or len(rows) != 500 or len({q["unique_id"] for q in rows}) != 500:
        raise ValueError("Expected MATH500")
    rows = rows[:limit]
    base = {"m7i": "Qwen2.5-7B-Instruct", "r1": "DeepSeek-R1-Distill-Qwen-7B", "q14": "Qwen2.5-14B-Instruct"}[profile]
    sampler = {"temperature": 1.2, "top_p": 0.95, "min_p": 0.05 if profile == "m7i" else 0.0}
    if mode in MODES:
        return generate(mode, model, rows, sampler, dest)
    if mode != "report":
        raise ValueError(mode)
    gpu = (out / "provenance/gpu").read_text().strip()
    digest = hashlib.sha256()
    for file in sorted(model.glob("*.safetensors")):
        with file.open("rb") as stream:
            hashlib.file_digest(stream, lambda: digest)
    config = {
        "base_model": base,
        "method": "TreeRL",
        "training_job": train,
        "training_seed": seed,
        "training_run": out.name,
        "training_group": f"{base}-TreeRL-{gpu}",
        "training_gpus": 4,
        "training_commit": (out / "success").read_text().strip(),
        "checkpoint_step": step,
        "model_safetensors_sha256": digest.hexdigest(),
        "model": str(model),
        "dataset": "MATH500",
        "num_examples": limit,
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "eval_job": os.environ["SLURM_JOB_ID"],
        "eval_gpu": torch.cuda.get_device_name(),
        "engine": ENGINE,
        "vllm": "0.8.5 V0",
        "sampling": sampler,
        "prompt_cap": PROMPT,
        "response_cap": CAP,
        "k": K,
        "tree": TREE,
        "bootstrap_samples": len(DRAWS),
        "bootstrap_seed": 42,
        "batch_size": BATCH,
    }
    report(out, dest, step, rows, config)


if __name__ == "__main__":
    action, run_dir, folder, update, size, recipe, training_seed, job = sys.argv[1:]
    main(action, Path(run_dir), Path(folder), int(update), int(size), recipe, int(training_seed), job)
