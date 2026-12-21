"""Aggregate completed latency runs without combining different checkpoints or seeds."""

import argparse
import json
import random
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean, median


def summarize(rows, deadlines):
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated question ID within procedure")
    return [
        len(rows),
        round(100 * mean(r["correct"] for r in rows), 2),
        round(median(r["latency_s"] for r in rows), 3),
        round(mean(r["generated_tokens"] for r in rows), 1),
        *[
            round(100 * mean(r["correct"] and r["latency_s"] <= d for r in rows), 2)
            for d in deadlines
        ],
    ]


def bootstrap_vote(answers, gold, equivalent, rng, samples=1000):
    """Resample six answers with replacement. Ties go to the first drawn cluster."""
    if len(answers) != 6:
        raise ValueError("Expected exactly six answers")
    clusters = []
    labels = []
    for answer in answers:
        if not answer:
            labels.append(None)
            continue
        for index, representative in enumerate(clusters):
            if equivalent(answer, representative):
                break
        else:
            index = len(clusters)
            clusters.append(answer)
        labels.append(index)
    winners = Counter()
    for _ in range(samples):
        counts = Counter(x for x in rng.choices(labels, k=6) if x is not None)
        if counts:
            winners[max(counts, key=counts.get)] += 1
    return sum(n for i, n in winners.items() if equivalent(clusters[i], gold)) / samples


def bootstrap_accuracy(rows, config):
    # Load only the grader so GPU initialization cannot contaminate the Markdown report.
    grader = Path(__file__).resolve().parents[1] / "openrlhf/utils/math_verifier.py"
    equivalent = runpy.run_path(str(grader))["equivalent"]

    with Path(config["data"]).open() as stream:
        gold = {
            r.get("unique_id", i): str(r["Answer"])
            for i, r in enumerate(map(json.loads, stream))
        }
    rng = random.Random(config["seed"])
    return round(
        100
        * mean(
            bootstrap_vote(
                r["candidate_answers"], gold[r["question_id"]], equivalent, rng
            )
            for r in rows
        ),
        2,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--combined", action="store_true", help="Print all procedures in one table"
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Add offline maj@6 using 1000 resamples per question (six paths only)",
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--deadlines", type=float, nargs="+", default=[15, 20, 25, 30, 60, 90]
    )
    args = parser.parse_args()
    header = [
        "Procedure",
        "N",
        "Acc %",
        "Median s",
        "Mean tokens/q",
        *[f"Correct by {d:g}s (%)" for d in args.deadlines],
    ]
    if args.bootstrap:
        header.append("Bootstrap maj@6 %")
    if args.combined:
        header += ["Checkpoint", "GPU", "Seed"]
        print(" | ".join(header))
        print(" | ".join(["---"] * len(header)))
    for run in args.runs:
        config = json.loads((run / "config.json").read_text())
        if not args.combined:
            print(
                f"\n{run} · {config['model']} · {config['gpu']} · seed {config['seed']}\n"
            )
            print(" | ".join(header))
            print(" | ".join(["---"] * len(header)))
        for procedure in config["procedures"]:
            rows = list(
                map(json.loads, (run / f"{procedure}.jsonl").read_text().splitlines())
            )
            if len(rows) != config["questions"]:
                raise ValueError(f"Incomplete {procedure} in {run}")
            values = [procedure, *summarize(rows, args.deadlines)]
            if args.bootstrap:
                values.append(bootstrap_accuracy(rows, config))
            if args.combined:
                values.extend([config["model"], config["gpu"], config["seed"]])
            print(" | ".join(map(str, values)))


if __name__ == "__main__":
    main()
