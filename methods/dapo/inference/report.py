"""Publish one W&B inference run per DAPO checkpoint, with all four MATH500 decoders."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import wandb
from safetensors import safe_open


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weight_files(model):
    """Validate the safetensors headers and return the exact files vLLM should load."""
    index = model / "model.safetensors.index.json"
    expected = {}
    if index.exists():
        for key, name in read(index)["weight_map"].items():
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name in {index}: {name!r}")
            expected.setdefault(name, set()).add(key)
        if not expected:
            raise ValueError(f"Empty weight map in {index}")
    else:
        expected["model.safetensors"] = None

    files = [model / name for name in sorted(expected)]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty weights: {path}")
        with safe_open(path, framework="numpy") as weights:
            keys = set(weights.keys())
        if not keys or (expected[path.name] is not None and keys != expected[path.name]):
            raise ValueError(f"Tensor names in {path} do not match {index}")
    return files


def weight_metadata(model):
    """Hash the weight bytes in filename order, preserving single-file checksums."""
    files = weight_files(model)
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as stream:
            hashlib.file_digest(stream, lambda: digest)
    return {
        "model_safetensors_files": [p.name for p in files],
        "model_safetensors_sha256": digest.hexdigest(),
    }


def check_checkpoint(out, step):
    checkpoint = out / "ckpt" / f"global_step_{step}"
    data = checkpoint / "data.pt"
    if not data.is_file() or not data.stat().st_size:
        raise ValueError(f"Missing or empty checkpoint state: {data}")
    files = weight_files(checkpoint / "actor/huggingface")
    print(f"Update {step} validated {len(files)} weight file(s) in {files[0].parent}")


def results(folder, data):
    """Check question order and recompute each accuracy from the saved predictions."""
    summary = read(folder / "summary.json")
    if summary["num_examples"] != 500 or summary["tree_generated_sequences_cap"] != 30:
        raise ValueError("Expected MATH500 greedy and Tree30")
    metrics = {
        f"math500/{k.replace('flat_', 'greedy_').replace('tree_', 'tree30_')}": v
        for k, v in summary.items()
        if isinstance(v, (float, int)) and k not in ("seed", "step")
    }
    metrics["checkpoint_step"] = summary["step"]
    metrics["math500/tree30_minus_greedy_pp"] = 100 * (summary["tree_accuracy"] - summary["flat_accuracy"])
    metrics["math500/iid16_samples_per_question"] = 16
    metrics["math500/iid16_bootstrap_samples"] = 1000
    metrics["math500/iid16_bootstrap_seed"] = 42
    for mode in ("iid16", "tree16"):
        scores = read(folder / mode / "summary.json")
        config = read(folder / mode / "config.json")
        if scores["checkpoint_step"] != summary["step"] or config["model"] != summary["model"]:
            raise ValueError(f"Mismatched {mode} checkpoint")
        metrics.update(scores["metrics"])

    def rows(path):
        return map(json.loads, path.read_text().splitlines())

    table = wandb.Table(
        columns=[
            "id",
            "greedy_answer",
            "greedy_correct",
            "tree30_answer",
            "tree30_correct",
            "tree30_votes",
            "iid16_maj",
            "tree16_maj",
            "tree16_mean",
        ]
    )
    predictions = [rows(folder / mode / "predictions.jsonl") for mode in (".", "iid16", "tree16")]
    for q, row, iid, tree in zip(rows(data), *predictions, strict=True):
        if not q["unique_id"] == row["id"] == iid["id"] == tree["id"]:
            raise ValueError("MATH500 predictions are out of order")
        greedy, vote = row["flat"], row["tree"]
        table.add_data(
            row["id"],
            str(greedy["answer"]),
            greedy["correct"],
            str(vote["answer"]),
            vote["correct"],
            vote["votes"],
            iid["bootstrap_correct"] / 1000,
            tree["bootstrap_correct"] / 1000,
            sum(tree["trajectory_correct"]) / 16,
        )
    for col, key in [
        (2, "greedy_accuracy"),
        (4, "tree30_accuracy"),
        (6, "iid16_accuracy"),
        (7, "tree16_accuracy"),
        (8, "tree16_mean_at_16"),
    ]:
        if len(table.data) != 500 or abs(sum(row[col] for row in table.data) / 500 - metrics[f"math500/{key}"]) > 1e-10:
            raise ValueError(f"Incorrect {key} summary")
    return metrics, table


def main(out, step):
    src = out / "provenance"
    data = src / "minimal_math500.jsonl"
    folder = out / "eval" / "dapo" / f"step_{step:03}"
    model = out / "ckpt" / f"global_step_{step}" / "actor/huggingface"
    metrics, table = results(folder, data)
    if metrics["checkpoint_step"] != step or Path(read(folder / "summary.json")["model"]) != model:
        raise ValueError("Unexpected checkpoint")
    job = (src / "training_job").read_text().strip()
    group = (src / "training_group").read_text().strip()
    config = {
        "base_model": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "method": "DAPO",
        "training_seed": 45,
        "training_job": job,
        "training_run": (src / "training_run").read_text().strip(),
        "training_hardware": read(out / "gpus.json"),
        "checkpoint_step": step,
        "optimizer_update": step,
        **weight_metadata(model),
        "dataset": "MATH500",
        "eval_dataset_sha256": sha256(data),
        "eval_gpu": read(folder / "tree16/config.json")["eval_gpu"],
        "eval_seed": 20250906,
        "greedy_temperature": 0,
        "tree_parameters": read(folder / "summary.json")["tree_parameters"],
        "temperature": 1.2,
        "top_p": 0.95,
        "precision": "bfloat16",
        "vllm": "0.8.5 V0",
        "tree16": read(folder / "tree16/config.json"),
        "iid16": read(folder / "iid16/config.json"),
    }
    info = folder / "training_info.json"
    files = [info, folder / "summary.json", folder / "predictions.jsonl"]
    for mode in ("iid16", "tree16"):
        files.extend(folder / mode / name for name in ("predictions.jsonl", "config.json", "summary.json"))
    receipt = folder / "published.json"
    if receipt.exists():
        # A later Slurm allocation may retry verification of the original upload.
        original = read(info)
        config["eval_allocation"] = original["eval_allocation"]
        if config != original:
            raise ValueError("Evaluation metadata differs from the published checkpoint")
    else:
        config["eval_allocation"] = os.environ["SLURM_JOB_ID"]
        info.write_text(json.dumps(config, indent=2))
        with wandb.init(
            entity=os.environ["WANDB_ENTITY"],
            project=os.environ["WANDB_PROJECT"],
            id=f"eval-dapo-{job}-{step}",
            group=group,
            job_type="inference",
            resume="allow",
            name=f"inference-{out.name}-MATH500-step-{step:03}",
            config=config,
            settings=wandb.Settings(disable_git=True, save_code=False, x_disable_stats=True),
        ) as run:
            run.log({**metrics, "math500_predictions": table})
            run.summary.update(metrics)
            artifact = wandb.Artifact(
                f"dapo-1p5b-seed45-train{job}-step{step}-math500", type="evaluation", metadata=config
            )
            for file in files:
                artifact.add_file(str(file), name=str(file.relative_to(folder)))
                if file.parent != folder:
                    run.save(str(file), base_path=str(folder), policy="now")
            saved = run.log_artifact(artifact).wait()
            receipt.write_text(
                json.dumps({"path": run.path, "url": run.url, "artifact": saved.qualified_name, "digest": saved.digest})
            )
    published = read(receipt)
    api = wandb.Api(timeout=60)
    remote = api.run(published["path"])
    saved = api.artifact(published["artifact"], type="evaluation")
    if saved.digest != published["digest"] or remote.group != group or remote.job_type != "inference":
        raise ValueError("Unexpected W&B run or artifact")
    for k in (
        "checkpoint_step",
        "math500/greedy_accuracy",
        "math500/tree30_accuracy",
        "math500/iid16_accuracy",
        "math500/tree16_accuracy",
        "math500/tree16_mean_at_16",
    ):
        if abs(remote.summary[k] - metrics[k]) > 1e-10:
            raise ValueError(f"W&B score mismatch for {k}")
    downloaded = Path(saved.download(root=str(folder / "verified"), skip_cache=True))
    for file in files:
        if sha256(file) != sha256(downloaded / file.relative_to(folder)):
            raise ValueError(f"W&B file mismatch for {file}")
    (folder / "verified.json").write_text(json.dumps(dict(**published, scores=metrics), indent=2))
    print(published["url"], metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("steps", type=int, nargs="+")
    parser.add_argument("--check-only", action="store_true", help="Validate the checkpoint files without publishing")
    args = parser.parse_args()
    for step in args.steps:
        if args.check_only:
            check_checkpoint(args.out.resolve(), step)
        else:
            main(args.out.resolve(), step)
