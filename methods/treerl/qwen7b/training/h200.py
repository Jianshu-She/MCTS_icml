"""Stage pinned Qwen inputs and verify a completed H200 run on the compute node."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
Q14 = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
Q14_FILES = {
    "config.json": "0f2085dbbe2ee251bd6a6a0797d84a6ce34436044d629aa3cba793b43d311a9e",
    "generation_config.json": "ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9",
    "model-00001-of-00008.safetensors": "b477be7572f0ab3ae3cbba38d508cc33e70600b2045669c4ad848051c3432094",
    "model-00002-of-00008.safetensors": "eb356aacae443e30f52712b1e98fadf206976365e2f5ee886321b0bb38c7cea8",
    "model-00003-of-00008.safetensors": "cee9dbdf738ce61adb21c70ad5c5585747caaab6457c9ffc3bfa20d73127c2c6",
    "model-00004-of-00008.safetensors": "b1201a6edcac8ef96a37040524fe37a5a84e446513ed40491e764a37302385fa",
    "model-00005-of-00008.safetensors": "fbbda3cdee31895d0c57d617449af5579d219df34f3d63f7a23acbfe7fb0a647",
    "model-00006-of-00008.safetensors": "f7ac652aa101717c97cfeccf5109985cca5b04529b57d3f4d2ec7a802266296b",
    "model-00007-of-00008.safetensors": "e9115e615b575acb6e8b3a06524b32cbf7f680f07517125e4334f62c3f4acb0d",
    "model-00008-of-00008.safetensors": "a77f603d8368749c19d3ac9cf2a300e476edcc794ea41af8e473ee12935eadb8",
    "model.safetensors.index.json": "46627f7a9e851d9cede6a7a4c49999082148ced9c22d2b9cfaaa5ba8b65dc68f",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}
INSTRUCT = "a09a35458c702b33eeacc393d103063234e8bc28"
MATH = "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d"
TOKENIZER = ["config.json", "tokenizer_config.json", "tokenizer.json"]
R1 = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
# Check the tokenizer, index and weights even when staging from a shared local cache.
MATH_FILES = {
    "config.json": "3a6dd7a4b3e6dd81c05ec943d837166508ceb953e1ce2baa57c84611d4765ef0",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "d743761ff02297cc5cdf38a612b0f78d5cdf5ceb3f251ab1d25ad353d24b1887",
}
R1_FILES = {
    "config.json": "8290d3c1e385e2616572eb6926f7e2745f901d1c13da95970326a8a73f6c379c",
    "generation_config.json": "72cbec1015da9ed03ad025483005cbf6481403abf947adfd54e504d1a66a2126",
    "model.safetensors.index.json": "788266ec033788abcf34b2cb8fe156ce300ae05d94d3d54c60f2ecffd8927a1a",
    "tokenizer.json": "88145e3c3249adc2546ede277e9819d6e405e19072456e4b521cbc724bd60773",
    "tokenizer_config.json": "8ac8c85fb242563c2260baec0909debd69d718af6a0b3d90e6cab62b4d341cd5",
    "model-00001-of-000002.safetensors": "8b27be8d43b81d0cd19b3113ef88caf1a61c2fc602de77e3cce97aedcec184b4",
    "model-00002-of-000002.safetensors": "1780a9502f56f592cb4d6262c8c76ca8ad36a86b0257e052c672d87f49707e80",
}
INSTRUCT_FILES = {
    "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
    "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
    "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
    "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
    "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
}


def snapshot(name, revision, files, override_var, log):
    override = os.getenv(override_var)
    if override:
        folder = Path(override).resolve(strict=True)
    else:
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(name, revision=revision, allow_patterns=list(files)))
    for filename, expected in files.items():
        with (folder / filename).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        print(digest, f"{name}@{revision}/{filename}", file=log)
        if digest != expected:
            raise ValueError(f"Unexpected {name} file at {folder / filename}")
    return folder


def stage(out, profile):
    import torch

    if torch.cuda.device_count() != 4:
        raise ValueError("Expected exactly four visible GPUs")
    names = {torch.cuda.get_device_name(i) for i in range(4)}
    if len(names) != 1 or "H200" not in next(iter(names)) or "MIG" in next(iter(names)):
        raise ValueError(f"Expected four matching full H200s, got {names}")
    (out / "provenance/gpu").write_text(names.pop().removeprefix("NVIDIA ").replace(" ", "-") + "\n")
    with (out / "provenance/model.sha256").open("w") as log:
        # Actor selects Qwen's SDPA loader from the model path, including for R1-Distill.
        view = out / "Qwen-base"
        if profile in ("r1", "q14"):
            if profile == "q14":
                files = Q14_FILES
                base = snapshot("Qwen/Qwen2.5-14B-Instruct", Q14, files, "QWEN14B_INSTRUCT", log)
            else:
                files = R1_FILES
                base = snapshot("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", R1, files, "R1_7B", log)
            view.mkdir()
            for name in files:
                (view / name).symlink_to(base / name)
        elif profile == "m7i":
            base = snapshot("Qwen/Qwen2.5-7B-Instruct", INSTRUCT, INSTRUCT_FILES, "QWEN7B_INSTRUCT", log)
            math = snapshot("Qwen/Qwen2.5-Math-7B-Instruct", MATH, MATH_FILES, "QWEN_MATH7B_INSTRUCT", log)
            subprocess.run(
                [sys.executable, Q / "training/build_mathsys_view.py", view],
                env=dict(os.environ, QWEN7B_INSTRUCT=str(base), QWEN_MATH7B_INSTRUCT=str(math)),
                check=True,
            )
        else:
            raise ValueError(f"Unknown profile {profile}")
    if json.loads((base / "config.json").read_text())["max_position_embeddings"] < 9216:
        raise ValueError("The base model cannot fit a 1024 + 8192 context")


def check_export(folder, step=None):
    from safetensors import safe_open

    if step is not None:
        marker = json.loads((folder / "checkpoint_complete.json").read_text())
        if marker != {"status": "complete", "global_step": step}:
            raise ValueError(f"Bad completion marker in {folder}")
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or sum((folder / file).stat().st_size for file in shards) < index["metadata"]["total_size"]:
        raise ValueError(f"Incomplete sharded export in {folder}")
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
    smoke = updates in (2, 3)
    for step in [updates] if smoke else range(10, updates + 1, 10):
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
        result = smoke_eval(out / f"ckpt/_actor_global_step{updates}")
        (out / "smoke-eval.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    path = Path(sys.argv[2])
    if sys.argv[1] == "stage":
        stage(path, sys.argv[3])
    elif sys.argv[1] == "verify":
        verify(path, int(sys.argv[3]))
    else:
        raise SystemExit("Expected stage or verify")
