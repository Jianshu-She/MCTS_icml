#!/usr/bin/env python3
"""Build the 7B base model view Qwen2.5-7B-Instruct-mathsys (CPU only).

Usage: QWEN7B_INSTRUCT=<local Qwen/Qwen2.5-7B-Instruct> QWEN_MATH7B_INSTRUCT=<local Qwen/Qwen2.5-Math-7B-Instruct> \
         python3 build_mathsys_view.py <out_dir> [--verify-only]

Every file of Qwen2.5-7B-Instruct (revision a09a3545 used for the release) is symlinked except two:
  tokenizer_config.json  : in chat_template both occurrences of the literal
                           "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." are replaced by the
                           exact literal Math-7B's template uses (copied from M/tokenizer_config.json, raw JSON text, so
                           the rest of the file stays byte-identical);
  generation_config.json : {"bos_token_id":151643,"pad_token_id":151643,"eos_token_id":[151645,151643]}.
The .cache download-metadata dir is not linked. Provenance: <out_dir>.build.json.
Then verifies: the view's chat_template equals M's exactly, and apply_chat_template (user turn only,
add_generation_prompt) gives token-identical prompts to M for the first 5 training questions.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
SRC = Path(os.environ["QWEN7B_INSTRUCT"])
M = Path(os.environ["QWEN_MATH7B_INSTRUCT"])
VIEW = Path([a for a in sys.argv[1:] if not a.startswith("--")][0]).resolve()
OLD = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
GEN = '{"bos_token_id":151643,"pad_token_id":151643,"eos_token_id":[151645,151643]}'
EDITED = {"tokenizer_config.json", "generation_config.json"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def math_literal_raw() -> str:
    raw = (M / "tokenizer_config.json").read_text()
    start = raw.index("Please reason step by step")
    end = raw.index("{}.", start) + 3
    lit = raw[start:end]
    assert raw.count(lit) == 2, raw.count(lit)
    return lit


def build():
    if VIEW.exists():
        raise SystemExit(f"{VIEW} exists; delete it by hand to rebuild")
    VIEW.mkdir(parents=True)
    links = []
    for f in sorted(SRC.iterdir()):
        if f.name in EDITED or f.name == ".cache" or not f.is_file():
            continue
        os.symlink(f, VIEW / f.name)
        links.append(f.name)
    raw = (SRC / "tokenizer_config.json").read_text()
    assert raw.count(OLD) == 2, raw.count(OLD)
    lit = math_literal_raw()
    (VIEW / "tokenizer_config.json").write_text(raw.replace(OLD, lit))
    (VIEW / "generation_config.json").write_text(GEN + "\n")
    meta = SRC / ".cache/huggingface/download/config.json.metadata"
    revision = meta.read_text().split()[0] if meta.exists() else None
    info = {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": str(SRC),
        "source_revision": revision,
        "symlinked": links,
        "replaced_literal": OLD,
        "with_raw_json_literal": lit,
        "tokenizer_config_sha256": sha(VIEW / "tokenizer_config.json"),
        "source_tokenizer_config_sha256": sha(SRC / "tokenizer_config.json"),
        "generation_config": json.loads(GEN),
    }
    VIEW.with_name(VIEW.name + ".build.json").write_text(json.dumps(info, indent=1) + "\n")
    print("built", VIEW, "links:", len(links))


def verify(n=5):
    from transformers import AutoTokenizer

    tv = json.loads((VIEW / "tokenizer_config.json").read_text())
    tm = json.loads((M / "tokenizer_config.json").read_text())
    ts_ = json.loads((SRC / "tokenizer_config.json").read_text())
    assert tv["chat_template"] == tm["chat_template"], "view chat_template != M chat_template"
    assert {k: v for k, v in tv.items() if k != "chat_template"} == {
        k: v for k, v in ts_.items() if k != "chat_template"
    }
    assert json.loads((VIEW / "generation_config.json").read_text()) == json.loads(GEN)
    for f in SRC.iterdir():
        if f.is_file() and f.name not in EDITED:
            assert (VIEW / f.name).is_symlink() and (VIEW / f.name).resolve() == f.resolve(), f.name
    a = AutoTokenizer.from_pretrained(str(M), trust_remote_code=True)
    b = AutoTokenizer.from_pretrained(str(VIEW), trust_remote_code=True)
    train = Q / "data" / "math_train_1600.jsonl"
    qs = [json.loads(l)["text"] for l in open(train)][:n]
    same = 0
    for q in qs:
        msg = [{"role": "user", "content": q}]
        ia = a.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
        ib = b.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
        same += ia == ib
    print(f"token-identical prompts: {same}/{len(qs)} (data {train})")
    print(
        "example:",
        repr(b.apply_chat_template([{"role": "user", "content": qs[0]}], tokenize=False, add_generation_prompt=True)),
    )
    print("eos", a.eos_token_id, b.eos_token_id, "len", len(a), len(b))
    assert same == len(qs) and a.eos_token_id == b.eos_token_id and len(a) == len(b)
    print("VERIFY OK")


if __name__ == "__main__":
    if "--verify-only" not in sys.argv:
        build()
    verify()
