"""Validate and summarize completed profile directories without loading vLLM."""

import json
import math
import sys
from pathlib import Path
from statistics import median


def summarize(folder):
    cfg = json.loads((folder / "config.json").read_text())
    batches = [
        json.loads(line) for line in (folder / "batches.jsonl").read_text().splitlines()
    ]
    summary = json.loads((folder / "summary.json").read_text())
    votes = [v for b in batches for v in b["predictions"]]
    if (
        [v["question_id"] for v in votes] != cfg["ids"]
        or len(set(cfg["ids"])) != 32
        or cfg["warmup"] in cfg["ids"]
        or any(len(b["predictions"]) != cfg["batch"] for b in batches)
        or any(len(v["candidate_answers"]) != 6 for v in votes)
    ):
        raise ValueError(f"Incomplete or mismatched predictions in {folder}")
    for b in batches:
        if not math.isclose(sum(b["stages"].values()), b["seconds"]):
            raise ValueError(f"Stage mismatch in {folder}")
    total = sum(b["seconds"] for b in batches)
    stages = summary["stages_s"]
    if not math.isclose(sum(stages.values()), total):
        raise ValueError(f"Summary mismatch in {folder}")
    print(
        f"| {folder.name} | {median(b['seconds'] for b in batches):.3f} | "
        f"{len(votes) / total:.3f} | {sum(v['generated_tokens'] for v in votes) / total:.1f} | "
        f"{sum(v['correct'] for v in votes)}/{len(votes)} | {summary['peak_torch_gib']:.2f} |"
    )
    if cfg["method"] == "tree6":
        keys = ("root_processing", "fork_selection", "branch_setup")
        gaps = [sum(b["stages"][k] for k in keys) for b in batches]
        return (
            f"**{folder.name}** median inter-round gap {median(gaps) * 1000:.2f} ms "
            f"({100 * sum(gaps) / total:.3f}% of total time).\n\n"
            "| Stage | Mean ms/batch | Share of time |\n| --- | ---: | ---: |\n"
            + "\n".join(
                f"| {k} | {1000 * v / len(batches):.3f} | {100 * v / total:.3f}% |"
                for k, v in stages.items()
            )
        )


if __name__ == "__main__":
    print(
        "| Run | Median batch s | Questions/s | Tokens/s | Correct | Peak PyTorch GiB |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for path in sys.argv[1:]:
        folders = sorted(p.parent for p in Path(path).glob("*-b*/summary.json"))
        if not folders:
            raise SystemExit(f"No completed configurations in {path}")
        for table in [summarize(f) for f in folders]:
            if table:
                print("\n" + table)
