"""Check a pair of step-100 MATH500 runs before extending the existing W&B summary."""

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean, median

from online_calibration import CAP, SEED, SOURCES, sha, summarize
from resume_latency import load_completed


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def evaluate(folder, questions, settings, cutoff):
    config = read(folder / "config.json")
    expected = {**settings, "threshold": cutoff, "procedures": ["online_tree"], "questions": 500}
    if any(config.get(k) != value for k, value in expected.items()):
        raise ValueError(f"Incorrect decoder configuration in {folder}")
    rows = load_completed(folder, expected, questions)
    if len(rows) != 500:
        raise ValueError(f"Incomplete evaluation in {folder}")
    for row in rows:
        lengths = row["continuation_lengths"]
        if len(lengths) != row["generated_sequences"] or sum(lengths) != row["generated_tokens"]:
            raise ValueError("Token or path count mismatch")
        if len(row["split_offsets"]) != 2 or not isinstance(row["correct"], bool):
            raise ValueError("Expected two roots and a graded vote")
        for split, score in zip(row["split_offsets"], row["split_scores"], strict=True):
            if (split is None) != (score is None) or (score is not None and not score > cutoff):
                raise ValueError("Unexpected fork")
    return {
        "accuracy": mean(row["correct"] for row in rows),
        "fork_rate": sum(row["forks"] for row in rows) / (2 * len(rows)),
        "mean_paths": mean(row["generated_sequences"] for row in rows),
        "mean_tokens": mean(row["generated_tokens"] for row in rows),
        "median_latency_s": median(row["latency_s"] for row in rows),
        "mean_latency_s": mean(row["latency_s"] for row in rows),
    }


def report(out, source):
    src = out / "provenance"
    folder = out / "step_100" / f"online_{source}"
    cal = read(folder / "calibration.json")
    prior = read(src / "tree16-config.json")
    data = src / "minimal_math500.jsonl"
    questions = list(map(json.loads, data.read_text().splitlines()))
    if len(questions) != 500 or len({q["unique_id"] for q in questions}) != 500 or sha(data) != prior["dataset_sha256"]:
        raise ValueError("MATH500 does not match the previous evaluation")
    if cal["source"] != source or cal["roots"] != {"last10": 960, "fresh50": 300}[source]:
        raise ValueError("Invalid calibration source or sample size")
    if any(cal[k] != v for k, v in summarize(cal["peak_surprisals_nats"]).items()):
        raise ValueError("Incorrect calibration statistics")
    settings = {
        "model": prior["model"],
        "data": str(data),
        "cap": CAP,
        "prompt_cap": CAP,
        "temperature": 1.2,
        "top_p": 0.95,
        "min_p": 0.0,
        "seed": SEED,
        "warmup_id": "test/precalculus/801.json",
        "gpu": prior["eval_gpu"],
        "vllm": prior["vllm"],
    }
    metrics = {f"calibration/{folder.name}_{key}": cal[key] for key in ("roots", "prompts", "mean_peak_nats")}
    for target, cutoff in cal["thresholds_nats"].items():
        name = f"{folder.name}_{target}"
        metrics[f"calibration/{name}_threshold_nats"] = cutoff
        metrics[f"calibration/{name}_fork_rate"] = cal["fork_rates"][target]
        scores = evaluate(folder / target, questions, settings, cutoff)
        metrics.update({f"math500/{name}_{key}": value for key, value in scores.items()})
    summary = {
        "checkpoint_step": 100,
        "training_seed": 45,
        "training_job": 25210,
        "job": (folder.parent / "job").read_text().strip(),
        "metrics": metrics,
        "model_safetensors_sha256": prior["model_safetensors_sha256"],
        "dataset_sha256": sha(data),
    }
    save(folder / "summary.json", summary)
    return folder, summary


def upload(run, folder, files):
    # As for Tree16, W&B needs file completion events on an already finished run.
    from wandb.sdk.internal.file_stream import FileStreamApi
    from wandb.sdk.internal.internal_api import Api

    stream = FileStreamApi(
        Api(), run.id, time.time(), timeout=40, settings={"entity": run.entity, "project": run.project}
    )
    for file in files:
        run.upload_file(str(file), root=str(folder.parent))
        stream.push_success("", str(file.relative_to(folder.parent)))
    stream.start()
    stream.finish(0)


def matches(run, scores):
    return all(k in run.summary and math.isclose(run.summary[k], v, abs_tol=1e-10) for k, v in scores.items())


def publish(out, folder, summary):
    import wandb

    previous = read(out / "provenance/tree16-verified.json")
    path = previous["run"].removeprefix("https://wandb.ai/").replace("/runs/", "/")
    api = wandb.Api(timeout=45)
    run = api.run(path)
    if (
        run.id != "eval-treerl-25210-25307-100"
        or run.group != previous["group"]
        or run.job_type != "inference"
        or run.state != "finished"
        or run.config["training_job"] != 25210
        or run.config["training_run"] != "seed45_tree-3839171120"
        or run.config["model_safetensors_sha256"] != summary["model_safetensors_sha256"]
        or not matches(run, previous["scores"])
    ):
        raise ValueError("W&B checkpoint or original scores changed")
    metrics = summary["metrics"]
    if not matches(run, {k: v for k, v in metrics.items() if k in run.summary}):
        raise ValueError("Refusing to overwrite existing results")
    files = [folder / "calibration.json", folder / "summary.json"]
    for target in ("p50", "p95"):
        files.extend([folder / target / "config.json", folder / target / "online_tree.jsonl"])
    if not (folder / "published.json").exists():
        upload(run, folder, files)
        run.summary.update(metrics)
        save(folder / "published.json", {"run": run.url, "metrics": metrics})
    scores = {**previous["scores"], **metrics}
    for delay in (5, 15, 40):
        time.sleep(delay)
        api.flush()
        current = api.run(path)
        if current.state != "finished" or not matches(current, scores):
            continue
        for file in files:
            name = str(file.relative_to(folder.parent))
            current.file(name).download(root=str(folder / "verified"), replace=True, exist_ok=True)
            if sha(file) != sha(folder / "verified" / name):
                raise ValueError(f"W&B file checksum mismatch for {name}")
        save(folder / "verified.json", {"run": current.url, "scores": scores})
        return
    raise RuntimeError("W&B summary not yet verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    folder, summary = report(args.out, args.source)
    print(summary, flush=True)
    if not args.local_only:
        publish(args.out, folder, summary)
