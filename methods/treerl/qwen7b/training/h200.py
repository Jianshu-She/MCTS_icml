"""Stage the pinned 7B inputs and verify a completed H200 run on the compute node."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
INSTRUCT = "a09a35458c702b33eeacc393d103063234e8bc28"
MATH = "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d"
TOKENIZER = ["config.json", "tokenizer_config.json", "tokenizer.json"]
# Weight hashes published by Qwen at INSTRUCT. Ignore any stale local model override.
SHARDS = {
    "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
    "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
    "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
    "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
}


def snapshot(name, revision, files):
    override = os.getenv("QWEN_MATH7B_INSTRUCT" if revision == MATH else "QWEN7B_INSTRUCT")
    if override:
        folder = Path(override).resolve(strict=True)
    else:
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(f"Qwen/{name}", revision=revision, allow_patterns=files))
    for filename in files:
        if not (folder / filename).stat().st_size:
            raise ValueError(f"Empty {folder / filename}")
    return folder


def stage(out):
    import torch

    if torch.cuda.device_count() != 4:
        raise ValueError("Expected exactly four visible GPUs")
    names = {torch.cuda.get_device_name(i) for i in range(4)}
    if len(names) != 1 or "H200" not in next(iter(names)) or "MIG" in next(iter(names)):
        raise ValueError(f"Expected four matching full H200s, got {names}")
    (out / "provenance/gpu").write_text(names.pop().removeprefix("NVIDIA ").replace(" ", "-") + "\n")
    files = [*TOKENIZER, "model.safetensors.index.json", *SHARDS]
    base = snapshot("Qwen2.5-7B-Instruct", INSTRUCT, files)
    math = snapshot("Qwen2.5-Math-7B-Instruct", MATH, TOKENIZER)
    with (out / "provenance/model.sha256").open("w") as log:
        for folder, subset in [(base, files), (math, TOKENIZER)]:
            for name in subset:
                with (folder / name).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                print(digest, folder / name, file=log)
                if name in SHARDS and digest != SHARDS[name]:
                    raise ValueError(f"Wrong Qwen2.5-7B-Instruct weights in {folder / name}")
    if json.loads((base / "config.json").read_text())["max_position_embeddings"] < 9216:
        raise ValueError("The base model cannot fit a 1024 + 8192 context")
    subprocess.run(
        [sys.executable, Q / "training/build_mathsys_view.py", out / "base"],
        env=dict(os.environ, QWEN7B_INSTRUCT=str(base), QWEN_MATH7B_INSTRUCT=str(math)),
        check=True,
    )


def check_export(folder, step=None):
    from safetensors import safe_open

    if step is not None:
        marker = json.loads((folder / "checkpoint_complete.json").read_text())
        if marker != {"status": "complete", "global_step": step}:
            raise ValueError(f"Bad completion marker in {folder}")
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or sum((folder / file).stat().st_size for file in shards) < index["metadata"]["total_size"]:
        raise ValueError(f"Incomplete 7B export in {folder}")
    for file in shards:
        expected = {key for key, shard in index["weight_map"].items() if shard == file}
        with safe_open(folder / file, framework="pt") as f:
            if set(f.keys()) != expected:
                raise ValueError(f"Shard index mismatch for {folder / file}")
    for name in [*TOKENIZER, "generation_config.json", *shards]:
        if not (folder / name).stat().st_size:
            raise ValueError(f"Empty {folder / name}")


def smoke_eval(folder):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # A short greedy decode only exercises the export and scoring pipeline.
    from openrlhf.utils.math_verifier import is_correct

    with (Q / "data/math500.jsonl").open() as stream:
        row = json.loads(next(stream))
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    ).eval()
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["Question"]}], add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(tokens, attention_mask=torch.ones_like(tokens), do_sample=False, max_new_tokens=128)
    text = tokenizer.decode(output[0, tokens.shape[1] :], skip_special_tokens=True)
    if not text.strip():
        raise ValueError("Checkpoint produced no text")
    return {"id": row["unique_id"], "response": text, "correct": bool(is_correct(text, row["Answer"]))}


def verify(out, updates):
    smoke = updates == 2
    for step in [2] if smoke else range(10, updates + 1, 10):
        check_export(out / f"ckpt/_actor_global_step{step}", step)
    check_export(out / "final")
    state = out / f"ckpt/_actor_ckpt_global_step{updates}/global_step{updates}"
    if len([p for p in state.glob("*optim_states.pt") if p.stat().st_size]) != 2:
        raise ValueError(f"Missing optimizer shards at {state}")
    for rank in (0, 1):
        with (out / f"calibration/rank-{rank}.jsonl").open() as stream:
            count = 0
            for count, line in enumerate(stream, 1):
                record = json.loads(line)
                if record["cap"] != 8192 or len(record["trees"]) != 6:
                    raise ValueError(f"Unexpected rollout at rank {rank}, record {count}")
        if count != updates * 8:
            raise ValueError(f"Expected {updates * 8} traces per actor, got {count} on rank {rank}")
    if not any(p.stat().st_size for p in (out / "wandb").glob(f"*/run-{out.name}.wandb")):
        raise ValueError("Missing local W&B run record")
    if smoke:
        result = smoke_eval(out / "ckpt/_actor_global_step2")
        (out / "smoke-eval.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    path = Path(sys.argv[2])
    if sys.argv[1] == "stage":
        stage(path)
    elif sys.argv[1] == "verify":
        verify(path, int(sys.argv[3]))
    else:
        raise SystemExit("Expected stage or verify")
