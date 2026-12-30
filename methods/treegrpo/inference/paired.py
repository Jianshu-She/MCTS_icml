"""One-question-at-a-time HotpotQA timing for a fixed Search-R1 policy."""

import argparse
import json
import math
import os
import random
import re
import string
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median, quantiles

from agent_tree import IID6, IID30, TREE6, TREE30, TURNS, decode
from backends import AgentEngine, Wikipedia
from wiki_inputs import INPUTS, REVISION, prepare

SEED = 20250906
PILOT = {"batch": ("batch", TREE6), "stream": ("stream", TREE6)}
COMPARISON = {
    "iid6": ("stream", IID6),
    "iid30": ("stream", IID30),
    "batch30": ("batch", TREE30),
    "stream30": ("stream", TREE30),
}
SUITES = {"pilot": PILOT, "comparison": COMPARISON}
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


def vote(answers, uid):
    """Plurality among normalized answers. Break ties without looking at gold or arrival order."""
    counts = Counter(normalize(a) for a in answers if a)
    if not counts:
        return None
    best = max(counts.values())
    tied = sorted(a for a, n in counts.items() if n == best)
    return random.Random(f"vote/{SEED}/{uid}").choice(tied)


def measure(engine, submit, sync, row, mode, suite=PILOT):
    engine.reset()
    sync()
    schedule, layout = suite[mode]
    start = time.perf_counter()
    prompt = prompt_ids(engine.tok, row["question"])
    result = decode(
        schedule,
        f"{SEED}/{row['id']}",
        prompt,
        engine,
        lambda text: engine.tok.encode(text, add_special_tokens=False),
        submit,
        layout=layout,
    )
    winner = vote(result["answers"], row["id"])
    sync()
    elapsed = time.perf_counter() - start
    gold = normalize(row["answer"])
    hits = [bool(a) and normalize(a) == gold for a in result["answers"]]
    return dict(
        result,
        id=row["id"],
        mode=mode,
        latency_s=elapsed,
        mean_em=mean(hits),
        vote=winner,
        maj=int(winner == gold),
        passed=int(any(hits)),
    )


def summarize(pairs, expected, suite=PILOT):
    if not expected or len(pairs) != len(expected) or any(p.keys() != suite.keys() for p in pairs):
        raise ValueError("Incomplete question set")
    metrics = {}
    for mode, (_, layout) in suite.items():
        rows = [p[mode] for p in pairs]
        for r, uid in zip(rows, expected, strict=True):
            depths = r["fork_depths"]
            if (
                r["id"] != uid
                or r["mode"] != mode
                or len(r["answers"]) != layout.width
                or len(r["eligible"]) != layout.roots
                or any(not 1 <= n <= TURNS + 1 for n in r["eligible"])
                or len(depths) != layout.roots * layout.children
                or any(not 0 <= d < r["eligible"][i // layout.children] for i, d in enumerate(depths))
                or any(d != depths[i - i % layout.siblings] for i, d in enumerate(depths))
                or r["vote"] != vote(r["answers"], uid)
                or not 0 <= r["maj"] <= r["passed"] == int(r["mean_em"] > 0)
                or not math.isfinite(r["latency_s"])
                or r["latency_s"] <= 0
                or r["generated_tokens"] <= 0
            ):
                raise ValueError(f"Bad {mode} record {uid}")
        if not any(r["searches"] for r in rows) or not any(any(r["answers"]) for r in rows):
            raise RuntimeError(f"No searches or no parsed answers for {mode}")
        metrics[f"hotpotqa/{mode}_mean_em"] = mean(r["mean_em"] for r in rows)
        metrics[f"hotpotqa/{mode}_maj@{layout.width}"] = mean(r["maj"] for r in rows)
        metrics[f"hotpotqa/{mode}_pass@{layout.width}"] = mean(r["passed"] for r in rows)
        times = [r["latency_s"] for r in rows]
        metrics[f"latency/{mode}_median_s"] = median(times)
        metrics[f"latency/{mode}_mean_s"] = mean(times)
        metrics[f"latency/{mode}_p95_s"] = (
            quantiles(times, n=100, method="inclusive")[94] if len(times) > 1 else times[0]
        )
        metrics[f"tokens/{mode}_mean_generated"] = mean(r["generated_tokens"] for r in rows)
        metrics[f"searches/{mode}_mean"] = mean(r["searches"] for r in rows)
    batch, stream = [name for name, (_, layout) in suite.items() if layout.sites]
    tree = suite[batch][1]
    for p in pairs:
        for i in range(tree.roots):
            if p[batch]["eligible"][i] == p[stream]["eligible"][i]:
                sl = slice(i * tree.children, (i + 1) * tree.children)
                if p[batch]["fork_depths"][sl] != p[stream]["fork_depths"][sl]:
                    raise RuntimeError("Fork mismatch for equal-length roots")
    metrics["diagnostics/changed_answer_sets"] = sum(p[batch]["answers"] != p[stream]["answers"] for p in pairs)
    metrics["diagnostics/early_forks"] = sum(p[stream]["early_forks"] for p in pairs)
    return metrics


def bench(root, out, limit, run, suite, max_num_seqs):
    import torch

    rows = questions(root)
    engine = AgentEngine(root / "agent", SEED, max_num_seqs)
    modes = tuple(suite)
    with ThreadPoolExecutor(max_workers=1) as pool:
        wiki = pool.submit(Wikipedia, root).result()

        def submit(queries):
            return pool.submit(wiki.search, queries)

        def sync():
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)

        # Warm all schedules and force an actual full-index lookup before timing.
        if not submit([rows[-1]["question"]]).result()[0]:
            raise RuntimeError("No passages from Wikipedia")
        for mode in modes:
            measure(engine, submit, sync, rows[-1], mode, suite)
        with (out / "pairs.jsonl").open("x") as f:
            for i, row in enumerate(rows[:limit]):
                offset = i % len(modes)
                order = modes[offset:] + modes[:offset]
                pair = {mode: measure(engine, submit, sync, row, mode, suite) for mode in order}
                print(json.dumps(pair, allow_nan=False), file=f, flush=True)
                print(i + 1, row["id"], *(f"{m} {pair[m]['latency_s']:.3f}s" for m in order), flush=True)
                run.log({"diagnostics/questions_completed": i + 1})
    pairs = [json.loads(line) for line in (out / "pairs.jsonl").read_text().splitlines()]
    return summarize(pairs, [row["id"] for row in rows[:limit]], suite)


def main():
    import torch
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "full"))
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="pilot")
    args = parser.parse_args()
    suite = SUITES[args.suite]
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
        "suite": args.suite,
        "max_num_seqs": 32 if args.suite == "comparison" else 8,
        "vote": "normalized plurality, skip missing, seeded tie break by question",
        "max_turns": TURNS,
        "max_tokens": 500,
        "max_obs": 500,
        "topk": 3,
        "max_prompt": 4096,
        "temperature": 1.0,
        "top_p": 1.0,
        "split": "fullwiki/validation",
        "modes": {m: {"schedule": s, **asdict(layout)} for m, (s, layout) in suite.items()},
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    gpu = gpus[0].removeprefix("NVIDIA ").replace(" ", "-")
    run = wandb.init(
        entity=os.environ["WANDB_ENTITY"],
        project=os.environ["WANDB_PROJECT"],
        group=f"Qwen2.5-3B-SearchR1-GRPO-{gpu}",
        id=f"treegrpo-wiki-{job}",
        job_type="inference",
        name=f"inference-SearchR1-3B-HotpotQA-{args.suite}-{args.stage}-{job}",
        config=config,
        tags=["treegrpo", "wiki-18", args.suite, args.stage],
        dir=str(args.out),
        settings=wandb.Settings(disable_git=True, save_code=False, console="off"),
    )
    try:
        print("W&B", run.url, flush=True)
        root = prepare(args.base, smoke and args.suite == "pilot")
        metrics = bench(root, args.out, config["questions"], run, suite, config["max_num_seqs"])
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
