"""Publish only complete verl model exports. Runs in the standalone HF 2.8 environment."""

import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

from hf_xet import hash_files
from huggingface_hub import HfApi

STEPS = (50, 100)
SUPPORT = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
}


def export_files(folder):
    """Select the model and tokenizer only, excluding local training state."""
    names = {p.name for p in folder.iterdir() if p.is_file() and not p.is_symlink()}
    if missing := {"config.json", "tokenizer_config.json", "tokenizer.json"} - names:
        raise ValueError(f"Missing export files in {folder}: {sorted(missing)}")
    config = json.loads((folder / "config.json").read_text())
    if (config["model_type"], config["hidden_size"], config["num_hidden_layers"]) != ("qwen2", 1536, 28):
        raise ValueError(f"Expected a Qwen2.5-Math-1.5B export in {folder}")
    if "model.safetensors.index.json" in names:
        weights = set(json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"].values())
    else:
        weights = {"model.safetensors"}
    if not weights <= names or not all(re.fullmatch(r"model(-\d{5}-of-\d{5})?\.safetensors", n) for n in weights):
        raise ValueError(f"Missing or invalid weight shards in {folder}")
    if sum((folder / n).stat().st_size for n in weights) <= 3_000_000_000:
        raise ValueError(f"Incomplete 1.5B model in {folder}")
    return [folder / n for n in sorted((SUPPORT & names) | weights)]


def publish(step, api, out, bucket):
    ck = out / "ckpt" / f"global_step_{step}"
    if step not in STEPS or not (ck / "data.pt").is_file():
        raise ValueError(f"Unexpected or incomplete checkpoint at {ck}")
    paths = export_files(ck / "actor" / "huggingface")
    prefix = f"dapo/{out.name}/ckpt/global_step_{step}/actor/huggingface"
    metadata = {
        "base_model": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "method": "DAPO",
        "verl_version": "0.4.1",
        "training_seed": 45,
        "optimizer_update": step,
        "prompts_per_update": 16,
        "trajectories_per_prompt": 30,
        "training_hardware": json.loads((out / "gpus.json").read_text()),
        "wandb_run": os.getenv("WANDB_RUN_ID"),
        "launcher_commit": (out / "provenance/commit").read_text().strip(),
    }
    meta = out / f"training_info-{step}.json"
    meta.write_text(json.dumps(metadata, indent=2) + "\n")
    add = [(file, f"{prefix}/{file.name}") for file in paths]
    add.append((meta, f"{prefix}/training_info.json"))
    expected = {}
    for (file, key), info in zip(add, hash_files([str(f) for f, _ in add]), strict=True):
        if info.file_size != file.stat().st_size or not info.file_size:
            raise ValueError(f"Empty or changing file {file}")
        expected[key] = (info.file_size, info.hash)
    if not api.bucket_info(bucket).private:
        raise RuntimeError("Expected a private HF bucket")

    def remote():
        return {f.path: (f.size, f.xet_hash) for f in api.get_bucket_paths_info(bucket, list(expected))}

    found = remote()
    if any(expected[k] != v for k, v in found.items()):
        raise RuntimeError("Destination has conflicting content")
    missing = [(f, k) for f, k in add if k not in found]
    if missing:
        api.batch_bucket_files(bucket, add=missing)
    if remote() != expected:
        raise RuntimeError(f"Incomplete remote export at {prefix}")
    receipt = out / f"verified-{step}.json"
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps({k: {"size": v[0], "xet_hash": v[1]} for k, v in expected.items()}, indent=2))
    temp.replace(receipt)
    print(f"Verified {len(expected)} files at hf://buckets/{bucket}/{prefix}")


def main(out):
    bucket = os.environ["HF_BUCKET"].rstrip("/").removeprefix("hf://buckets/")
    if not re.fullmatch(r"hf://buckets/[^/]+/[^/]+/?", os.environ["HF_BUCKET"]):
        raise ValueError("Expected HF_BUCKET=hf://buckets/<owner>/<bucket>")
    api = HfApi()
    pending = set(STEPS)
    marker = out / "ckpt/latest_checkpointed_iteration.txt"
    final_attempt = 0
    while pending:
        finished = (out / "training.exit").exists()
        latest = marker.read_text().strip() if marker.exists() else ""
        for step in sorted(pending):
            if latest.isdigit() and int(latest) >= step:
                try:
                    publish(step, api, out, bucket)
                    pending.remove(step)
                except Exception:  # noqa: BLE001 - retry either an HF or a local filesystem failure
                    traceback.print_exc()
        if not pending:
            return
        if finished:
            final_attempt += 1
            if not latest.isdigit() or int(latest) < min(pending) or final_attempt >= 6:
                raise RuntimeError(f"Unpublished steps {sorted(pending)}")
        time.sleep(30)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
