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

from agent_tree import IID6, IID30, ONLINE, TREE6, TREE30, TURNS, decode, online_slots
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
ONLINE_SUITE = {
    "iid6": ("stream", IID6),
    "iid30": ("stream", IID30),
    "stream30": ("stream", TREE30),
    "online": ("online", ONLINE),
}
SUITES = {"pilot": PILOT, "comparison": COMPARISON, "online": ONLINE_SUITE}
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
    if suite is ONLINE_SUITE:
        result.update(engine.diagnostics())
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


def check_path_accounting(r, layout):
    depths = r["fork_depths"]
    roots = r["fork_roots"]
    if len(r["answers"]) != layout.roots + len(depths) or len(roots) != len(depths):
        raise ValueError("Answer and fork counts disagree")
    if layout.probability is None:
        if (
            roots != [i for i in range(layout.roots) for _ in range(layout.children)]
            or any(not 0 <= d < r["eligible"][i] for i, d in zip(roots, depths, strict=True))
            or any(d != depths[j - j % layout.siblings] for j, d in enumerate(depths))
        ):
            raise ValueError("Bad fixed-width forks")
    else:
        # Independently replay all per-state draws from the recorded root lengths.
        selected = [
            (i, d)
            for i, k in enumerate(r["eligible"])
            for d in range(k)
            for _ in online_slots(f"{SEED}/{r['id']}", layout, i, d)
        ]
        if list(zip(roots, depths, strict=True)) != selected or r["early_forks"] != len(selected):
            raise ValueError("Missing or late online fork")


def check_native(r, layout):
    # Each search or invalid action consumes one extra turn request.
    expected = len(r["answers"]) + r["searches"] + r["invalid_actions"]
    if (
        r["requests"] != expected
        or r["prefills"] + r["shared_forks"] != expected
        or r["shared_forks"] < layout.roots - 1 + r["early_forks"]
        or r["prefills"] < 1
        or r["engine_steps"] < 1
    ):
        raise ValueError(f"Bad shared prefill accounting for {r['mode']} on {r['id']}")


def summarize(pairs, expected, suite=PILOT):
    if not expected or len(pairs) != len(expected) or any(p.keys() != suite.keys() for p in pairs):
        raise ValueError("Incomplete question set")
    metrics = {}
    for mode, (_, layout) in suite.items():
        rows = [p[mode] for p in pairs]
        for r, uid in zip(rows, expected, strict=True):
            if (
                r["id"] != uid
                or r["mode"] != mode
                or len(r["eligible"]) != layout.roots
                or any(not 1 <= n <= TURNS + 1 for n in r["eligible"])
                or r["vote"] != vote(r["answers"], uid)
                or not 0 <= r["maj"] <= r["passed"] == int(r["mean_em"] > 0)
                or not math.isfinite(r["latency_s"])
                or r["latency_s"] <= 0
                or r["generated_tokens"] <= 0
            ):
                raise ValueError(f"Bad {mode} record {uid}")
            check_path_accounting(r, layout)
            if suite is ONLINE_SUITE:
                check_native(r, layout)
        if not any(r["searches"] for r in rows) or not any(any(r["answers"]) for r in rows):
            raise RuntimeError(f"No searches or no parsed answers for {mode}")
        metrics[f"hotpotqa/{mode}_mean_em"] = mean(r["mean_em"] for r in rows)
        if layout.probability is None:
            metrics[f"hotpotqa/{mode}_maj@{layout.width}"] = mean(r["maj"] for r in rows)
            metrics[f"hotpotqa/{mode}_pass@{layout.width}"] = mean(r["passed"] for r in rows)
        else:
            metrics[f"hotpotqa/{mode}_vote_em"] = mean(r["maj"] for r in rows)
            metrics[f"hotpotqa/{mode}_any_em"] = mean(r["passed"] for r in rows)
        if suite is ONLINE_SUITE:
            widths = [len(r["answers"]) for r in rows]
            for name, reduce in (("min", min), ("mean", mean), ("max", max)):
                metrics[f"diagnostics/{mode}_width_{name}"] = reduce(widths)
            for field in ("prefills", "shared_forks", "requests", "engine_steps", "invalid_actions"):
                metrics[f"diagnostics/{mode}_{field}"] = mean(r[field] for r in rows)
            metrics[f"diagnostics/{mode}_late_forks"] = sum(len(r["fork_depths"]) - r["early_forks"] for r in rows)
        times = [r["latency_s"] for r in rows]
        metrics[f"latency/{mode}_median_s"] = median(times)
        metrics[f"latency/{mode}_mean_s"] = mean(times)
        metrics[f"latency/{mode}_p95_s"] = (
            quantiles(times, n=100, method="inclusive")[94] if len(times) > 1 else times[0]
        )
        metrics[f"tokens/{mode}_mean_generated"] = mean(r["generated_tokens"] for r in rows)
        metrics[f"searches/{mode}_mean"] = mean(r["searches"] for r in rows)
    if suite is ONLINE_SUITE:
        return metrics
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
    if max_num_seqs < max(layout.width for _, layout in suite.values()):
        raise ValueError("Decoder must fit the largest possible tree")
    engine = AgentEngine(root / "agent", SEED, max_num_seqs, share=suite is ONLINE_SUITE)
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
            warm = measure(engine, submit, sync, rows[-1], mode, suite)
            if suite is ONLINE_SUITE:
                check_native(warm, suite[mode][1])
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
    parser.add_argument("stage", choices=("smoke", "subset", "full"))
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="pilot")
    args = parser.parse_args()
    suite = SUITES[args.suite]
    if args.stage != "smoke" and (args.stage == "subset") != (suite is ONLINE_SUITE):
        parser.error("The online comparison is limited to the subset stage after smoke")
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
        "questions": {"smoke": 2, "subset": 32, "full": 100}[args.stage],
        "suite": args.suite,
        "max_num_seqs": {"pilot": 8, "comparison": 32, "online": 64}[args.suite],
        "shared_prefill": suite is ONLINE_SUITE,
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
