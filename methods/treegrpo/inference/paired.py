"""One-question-at-a-time HotpotQA timing for a fixed Search-R1 policy."""

import argparse
import json
import math
import os
import re
import string
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from statistics import mean, median

from agent_tree import TREE6, TURNS, decode
from backends import AgentEngine, Wikipedia
from wiki_inputs import INPUTS, REVISION, prepare

SEED = 20250906
ROOTS, CHILDREN = TREE6.roots, TREE6.children
MODES = ("batch", "stream")
# Base question template from AMAP-ML/Tree-GRPO (19bf3fa0), Apache 2.0.
TEMPLATE = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
    "and it will return the top searched results between <information> and </information>. "
    "You can search as many times as your want. If you find no further external knowledge needed, you can directly provide "
    "the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. "
    "Question: {}\n"
)


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def questions(root):
    import pyarrow.parquet as pq

    path = root / "questions" / next(iter(INPUTS["questions"]["files"]))
    rows = pq.read_table(path, columns=["id", "question", "answer"]).slice(0, 101).to_pylist()
    if len({r["id"] for r in rows}) != 101 or not all(r["answer"] and r["question"] for r in rows):
        raise ValueError("Missing or repeated validation examples")
    return rows


def prompt_ids(tok, question):
    question = question.strip()
    prompt = TEMPLATE.format(question if question.endswith("?") else question + "?")
    return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)


def measure(engine, submit, sync, row, mode):
    engine.reset()
    sync()
    start = time.perf_counter()
    prompt = prompt_ids(engine.tok, row["question"])
    result = decode(
        mode,
        f"{SEED}/{row['id']}",
        prompt,
        engine,
        lambda text: engine.tok.encode(text, add_special_tokens=False),
        submit,
    )
    sync()
    elapsed = time.perf_counter() - start
    gold = normalize(row["answer"])
    em = mean(int(a is not None and normalize(a) == gold) for a in result["answers"])
    return dict(result, id=row["id"], mode=mode, latency_s=elapsed, mean_em=em)


def summarize(pairs, expected):
    if [pair["batch"]["id"] for pair in pairs] != expected:
        raise ValueError("Incomplete question set")
    metrics = {}
    for mode in MODES:
        rows = [p[mode] for p in pairs]
        for r, uid in zip(rows, expected, strict=True):
            if (
                r["id"] != uid
                or r["mode"] != mode
                or len(r["answers"]) != ROOTS * (1 + CHILDREN)
                or len(r["eligible"]) != ROOTS
                or len(r["fork_depths"]) != ROOTS * CHILDREN
                or any(not 0 <= d < r["eligible"][i // CHILDREN] <= TURNS + 1 for i, d in enumerate(r["fork_depths"]))
                or not math.isfinite(r["latency_s"])
                or r["latency_s"] <= 0
                or r["generated_tokens"] <= 0
            ):
                raise ValueError(f"Bad {mode} record {uid}")
        if not any(r["searches"] for r in rows) or not any(any(r["answers"]) for r in rows):
            raise RuntimeError(f"No searches or no parsed answers for {mode}")
        metrics[f"hotpotqa/{mode}_mean_em"] = mean(r["mean_em"] for r in rows)
        metrics[f"latency/{mode}_median_s"] = median(r["latency_s"] for r in rows)
        metrics[f"tokens/{mode}_mean_generated"] = mean(r["generated_tokens"] for r in rows)
        metrics[f"searches/{mode}_mean"] = mean(r["searches"] for r in rows)
    for p in pairs:
        for i in range(ROOTS):
            if p["batch"]["eligible"][i] == p["stream"]["eligible"][i]:
                sl = slice(i * CHILDREN, (i + 1) * CHILDREN)
                if p["batch"]["fork_depths"][sl] != p["stream"]["fork_depths"][sl]:
                    raise RuntimeError("Fork mismatch for equal-length roots")
    metrics["diagnostics/changed_answer_sets"] = sum(p["batch"]["answers"] != p["stream"]["answers"] for p in pairs)
    metrics["diagnostics/early_forks"] = sum(p["stream"]["early_forks"] for p in pairs)
    return metrics


def bench(root, out, limit, run):
    import torch

    rows = questions(root)
    engine = AgentEngine(root / "agent", SEED)
    with ThreadPoolExecutor(max_workers=1) as pool:
        wiki = pool.submit(Wikipedia, root).result()

        def submit(queries):
            return pool.submit(wiki.search, queries)

        def sync():
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)

        # Warm both schedules and force an actual full-index lookup before timing.
        if not submit([rows[-1]["question"]]).result()[0]:
            raise RuntimeError("No passages from Wikipedia")
        for mode in MODES:
            measure(engine, submit, sync, rows[-1], mode)
        with (out / "pairs.jsonl").open("x") as f:
            for i, row in enumerate(rows[:limit]):
                order = MODES if i % 2 == 0 else MODES[::-1]
                pair = {mode: measure(engine, submit, sync, row, mode) for mode in order}
                print(json.dumps(pair, allow_nan=False), file=f, flush=True)
                print(i + 1, row["id"], *(f"{m} {pair[m]['latency_s']:.3f}s" for m in order), flush=True)
                run.log({"diagnostics/questions_completed": i + 1})
    pairs = [json.loads(line) for line in (out / "pairs.jsonl").read_text().splitlines()]
    return summarize(pairs, [row["id"] for row in rows[:limit]])


def main():
    import torch
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "full"))
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    smoke = args.stage == "smoke"
    job = os.environ["SLURM_JOB_ID"]
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(gpus) != 2 or not all("A100" in name for name in gpus):
        raise RuntimeError(f"Expected two A100s, found {gpus}")
    config = {
        "stage": args.stage,
        "job": job,
        "commit": os.environ["RUN_COMMIT"],
        "seed": SEED,
        "gpus": gpus,
        "inputs": REVISION,
        "revisions": {k: v["revision"] for k, v in INPUTS.items()},
        "questions": 2 if smoke else 100,
        "roots": ROOTS,
        "children": CHILDREN,
        "max_turns": TURNS,
        "max_tokens": 500,
        "max_obs": 500,
        "topk": 3,
        "max_prompt": 4096,
        "temperature": 1.0,
        "top_p": 1.0,
        "split": "fullwiki/validation",
        "modes": MODES,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    gpu = gpus[0].removeprefix("NVIDIA ").replace(" ", "-")
    run = wandb.init(
        entity=os.environ["WANDB_ENTITY"],
        project=os.environ["WANDB_PROJECT"],
        group=f"Qwen2.5-3B-SearchR1-GRPO-{gpu}",
        id=f"treegrpo-wiki-{job}",
        job_type="inference",
        name=f"inference-SearchR1-3B-HotpotQA-{args.stage}-{job}",
        config=config,
        tags=["treegrpo", "wiki-18", args.stage],
        dir=str(args.out),
        settings=wandb.Settings(disable_git=True, save_code=False, console="off"),
    )
    try:
        print("W&B", run.url, flush=True)
        root = prepare(args.base, smoke)
        metrics = bench(root, args.out, config["questions"], run)
        report = json.dumps(metrics, indent=2, allow_nan=False)
        (args.out / "summary.json").write_text(report)
        print(report, flush=True)
        run.log(metrics)
        run.summary.update(metrics)
    except BaseException as e:
        with suppress(Exception):
            run.alert(title="Tree-GRPO inference failed", text=f"Slurm {job}: {type(e).__name__}. Check job log.")
        with suppress(Exception):
            run.finish(exit_code=1)
        raise
    run.finish()


if __name__ == "__main__":
    main()
