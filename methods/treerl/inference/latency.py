"""Serial question benchmark. Run from the repository root."""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from statistics import mean, median

os.environ["VLLM_USE_V1"] = "0"
import torch
import vllm
from evaluate_checkpoint import (
    LLM,
    GeneratedNode,
    SamplingParams,
    TreeNode,
    chosen_logprobs,
    encode_questions,
    equivalent,
    majority_vote,
    read_jsonl,
    tree_inference,
)
from resume_latency import load_completed
from vllm.sampling_params import RequestOutputKind

from openrlhf.utils.math_verifier import parse_answer

PROCEDURES = ("greedy", "iid6", "tree6", "tree30", "dynamic1", "dynamic6", "online_tree")


@dataclass
class PathState:
    ids: list = field(default_factory=list)
    lp: list = field(default_factory=list)
    text: str = ""
    done: bool = False
    split: int | None = None
    candidates: list = field(default_factory=list)


def dynamic(engine, prompt, params, width, cap, threshold, alternatives):
    """Each trajectory has at most one open fork. Other trajectories keep running."""
    paths = [PathState() for _ in range(width)]
    active = {}
    serial = count()
    tokens = forks = 0

    def start(path, branch):
        key = f"live-{next(serial)}"
        active[key] = path, branch
        engine.add_request(
            key,
            {"prompt_token_ids": prompt + path.ids},
            params(cap - len(path.ids), output_kind=RequestOutputKind.DELTA),
        )

    for path in paths:
        start(path, PathState())
    while active:
        for request in engine.step():
            path, branch = active[request.request_id]
            out = request.outputs[0]
            if not out.token_ids and not request.finished:
                continue
            if len(out.token_ids) != 1:
                raise RuntimeError("Expected single-token delta decoding")
            token = out.token_ids[0]
            lp = out.logprobs[0][token].logprob
            tokens += 1
            branch.ids.append(token)
            branch.lp.append(lp)
            boundary = "\n\n" in (branch.text[-1:] + out.text)
            branch.text = out.text or branch.text
            branch.done = request.finished
            if path.split is None and not request.finished and -lp > threshold:
                forks += 1
                path.ids.extend(branch.ids[:-1])
                path.lp.extend(branch.lp[:-1])
                path.split = len(path.ids)
                branch.ids = [token]
                branch.lp = [lp]
                path.candidates = [branch]
                for _ in range(alternatives):
                    other = PathState()
                    path.candidates.append(other)
                    start(path, other)
            if not request.finished and (path.split is None or not boundary):
                continue
            if not request.finished:
                engine.abort_request(request.request_id)
            del active[request.request_id]
            if path.split is not None:
                if any(owner is path for owner, _ in active.values()):
                    continue
                branch = max(path.candidates, key=lambda b: sum(b.lp) / len(b.lp))
                path.candidates = []
                path.split = None
            path.ids.extend(branch.ids)
            path.lp.extend(branch.lp)
            path.done = branch.done
            if not path.done:
                start(path, PathState())
    assert all(p.done and len(p.ids) <= cap for p in paths)
    return paths, tokens, forks


def online_tree(engine, tok, prompt, params, cap, threshold):
    """Keep both roots and two children per triggering root. No fallback."""
    trees = [[PathState()], [PathState()]]
    active = {}
    splits = [None, None]
    masked = [False, False]
    steps = 0

    def start(i, j):
        path = trees[i][j]
        key = f"online-{i}-{j}"
        active[key] = (i, j)
        engine.add_request(
            key,
            {"prompt_token_ids": prompt + path.ids},
            params(
                cap - len(path.ids), min_tokens=1, skip_special_tokens=False,
                output_kind=RequestOutputKind.DELTA,
            ),
        )

    for i in range(2):
        start(i, 0)
    while active:
        steps += 1
        for request in engine.step():
            i, j = active[request.request_id]
            out, = request.outputs
            if not out.token_ids and not request.finished:
                continue
            if len(out.token_ids) != 1:
                raise RuntimeError("Expected a single-token delta")
            token = out.token_ids[0]
            lp = float(out.logprobs[0][token].logprob)
            path = trees[i][j]
            if j == 0 and splits[i] is None and not masked[i] and not request.finished:
                if -lp > threshold:
                    # Resample the triggering token. Children share only its prefix.
                    splits[i] = len(path.ids)
                    for child in (1, 2):
                        trees[i].append(PathState(path.ids.copy(), path.lp.copy()))
                        start(i, child)
                else:
                    # TreeNode masks positions *after* answer/conclusion tokens.
                    text = tok.decode([token], skip_special_tokens=False).lower()
                    masked[i] = "answer" in text or "conclusion" in text
            path.ids.append(token)
            path.lp.append(lp)
            if request.finished:
                del active[request.request_id]

    # Keep root-first vote order regardless of completion order. Full path
    # probabilities include the prefix, while generated-token counts exclude it.
    nodes, lengths = [], []
    for i, tree in enumerate(trees):
        for j, path in enumerate(tree):
            node = TreeNode(i, j, tok.decode, path.ids, path.lp, max_length=cap)
            if not j:
                first = next((k for k, lp in enumerate(path.lp[:-1])
                              if not node.mask[k] and -lp > threshold), None)
                if first != splits[i]:
                    raise RuntimeError("Online split does not match the first eligible token")
            length = len(path.ids) - (splits[i] if j else 0)
            if length <= 0 or len(path.ids) > cap:
                raise RuntimeError("Invalid continuation length")
            lengths.append(length)
            nodes.append(GeneratedNode(node, length, len(prompt) + len(path.ids) - length, None))
    return dict(
        majority_vote(nodes),
        forks=sum(k is not None for k in splits),
        split_offsets=splits,
        split_scores=[None if k is None else -t[0].lp[k] for t, k in zip(trees, splits)],
        generated_sequences=len(nodes),
        generated_tokens=sum(lengths),
        continuation_lengths=lengths,
        engine_steps=steps,
        path_cap_hits=sum(len(n.node.token_id_list) == cap for n in nodes),
    )


def run(llm, tok, prompt, procedure, args, threshold):
    def params(cap, **kwargs):
        return SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            max_tokens=cap,
            logprobs=1,
            stop_token_ids=[tok.eos_token_id],
            allowed_token_ids=args.allowed_token_ids,
            **kwargs,
        )

    if procedure == "online_tree":
        return online_tree(llm.llm_engine, tok, prompt, params, args.cap, threshold)

    if procedure.startswith("tree"):
        m, n, t = (6, 2, 2) if procedure == "tree30" else args.tree6
        vote = tree_inference(
            llm,
            tok,
            [prompt],
            m=m,
            n=n,
            l=1,
            t=t,
            node_max_tokens=args.cap,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            allowed_token_ids=args.allowed_token_ids,
        )[0]
        if vote["generated_sequences"] != m * (1 + n * t):
            raise RuntimeError("Incomplete EPTree")
        return vote

    forks = 0
    if procedure.startswith("dynamic"):
        paths, tokens, forks = dynamic(
            llm.llm_engine,
            prompt,
            params,
            int(procedure[-1]),
            args.cap,
            threshold,
            args.alternatives,
        )
    else:
        greedy = procedure == "greedy"
        sp = (
            SamplingParams(
                temperature=0,
                max_tokens=args.cap,
                stop_token_ids=[tok.eos_token_id],
                allowed_token_ids=args.allowed_token_ids,
            )
            if greedy
            else params(args.cap, n=6 if procedure == "iid6" else 1)
        )
        outputs = llm.generate([{"prompt_token_ids": prompt}], sp, use_tqdm=False)[
            0
        ].outputs
        paths = [
            PathState(
                list(o.token_ids),
                [0.0] * len(o.token_ids) if greedy else chosen_logprobs(o),
            )
            for o in outputs
        ]
        tokens = sum(len(p.ids) for p in paths)
    nodes = [
        GeneratedNode(
            TreeNode(i, 0, tok.decode, p.ids, p.lp, max_length=args.cap),
            len(p.ids),
            len(prompt),
            None,
        )
        for i, p in enumerate(paths)
    ]
    if procedure == "calibrate":
        node = nodes[0].node
        return [-node.log_prob_list[i] for i in node.get_max_entropy_tokens(2)]
    return dict(
        majority_vote(nodes),
        generated_tokens=tokens,
        forks=forks,
        generated_sequences=len(paths),
        path_cap_hits=sum(len(p.ids) == args.cap for p in paths),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--procedures", nargs="+", choices=PROCEDURES, required=True)
    parser.add_argument("--data", default="datasets/eval/minimal_math500.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--cap", type=int, default=8192)
    parser.add_argument("--prompt-cap", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20250906)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--swap-space", type=float, help="vLLM CPU swap space in GiB")
    parser.add_argument("--warmup-id", help="Run one untimed question before clearing the cache")
    parser.add_argument("--calibration-size", type=int, default=32)
    parser.add_argument("--alternatives", type=int, default=2)
    parser.add_argument(
        "--tree6", type=int, nargs=3, default=[2, 1, 2], metavar=("M", "N", "T")
    )
    args = parser.parse_args()
    if "online_tree" in args.procedures and (
        args.threshold is None or not math.isfinite(args.threshold) or args.threshold < 0
    ):
        parser.error("online_tree requires an explicit nonnegative --threshold")
    m, n, t = args.tree6
    if (
        min(m, n, t, args.cap, args.alternatives, args.calibration_size) < 1
        or m * (1 + n * t) != 6
    ):
        parser.error("Use positive counts and a six-path Tree6 shape")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Expose exactly one CUDA GPU")
    rows = read_jsonl(Path(args.data), args.limit)
    warmup = None
    if args.warmup_id:
        warmup = next((r for r in rows if r.get("unique_id") == args.warmup_id), None)
        if warmup is None:
            parser.error("Warmup ID absent from the selected questions")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        vars(args),
        questions=len(rows),
        gpu=torch.cuda.get_device_name(),
        vllm=vllm.__version__,
        torch=torch.__version__,
    )
    options = {} if args.swap_space is None else {"swap_space": args.swap_space}
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        seed=args.seed,
        dtype="bfloat16",
        enforce_eager=False,
        enable_prefix_caching=True,
        disable_async_output_proc=True,
        max_model_len=args.cap + args.prompt_cap,
        max_seq_len_to_capture=args.cap + args.prompt_cap,
        max_num_seqs=32,
        generation_config="vllm",
        **options,
    )
    tok = llm.get_tokenizer()
    # Padded LM heads can sample IDs that vLLM rejects in branch prompts.
    # Build this once outside the timed loop and use it for every sampler.
    args.allowed_token_ids = sorted(set(tok.get_vocab().values()))
    meta["allowed_token_count"] = len(args.allowed_token_ids)

    def encode(row):
        return encode_questions(tok, [row], args.prompt_cap)[0]

    threshold = args.threshold
    if threshold is None and any(p.startswith("dynamic") for p in args.procedures):
        train = read_jsonl(Path("datasets/train/minimal_1600.jsonl"))
        indices = random.Random(args.seed).sample(
            range(len(train)), args.calibration_size
        )
        scores = []
        for i in indices:
            scores.extend(
                run(
                    llm,
                    tok,
                    encode({"Question": train[i]["text"]}),
                    "calibrate",
                    args,
                    None,
                )
            )
        threshold = median(scores)
        meta.update(calibration_indices=indices, calibration_scores=scores)
    meta["threshold"] = threshold
    completed = load_completed(args.resume_from, meta, rows) if args.resume_from else []
    if args.resume_from:
        meta["resumed_questions"] = len(completed)
        print(
            f"Reusing {len(completed)} completed questions from {args.resume_from}",
            flush=True,
        )
    (args.out / "config.json").write_text(json.dumps(meta, default=str, indent=2))
    for procedure in args.procedures:
        if warmup is not None:
            run(llm, tok, encode(warmup), procedure, args, threshold)
        if not llm.llm_engine.reset_prefix_cache():
            raise RuntimeError("Failed to reset prefix cache")
        parse_answer.cache_clear()
        results = completed.copy()
        with (args.out / f"{procedure}.jsonl").open("x") as stream:
            for result in completed:
                print(json.dumps(result, ensure_ascii=False), file=stream)
            stream.flush()
            start_index = len(completed)
            for i, row in enumerate(rows[start_index:], start_index):
                torch.cuda.synchronize()
                start = time.perf_counter()
                vote = run(llm, tok, encode(row), procedure, args, threshold)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                vote.update(
                    question_id=row.get("unique_id", i),
                    latency_s=elapsed,
                    correct=equivalent(vote["answer"], str(row["Answer"])),
                )
                results.append(vote)
                print(json.dumps(vote, ensure_ascii=False), file=stream, flush=True)
                print(
                    procedure,
                    i + 1,
                    round(elapsed, 3),
                    vote["generated_tokens"],
                    flush=True,
                )
        print(
            procedure,
            mean(r["correct"] for r in results),
            median(r["latency_s"] for r in results),
        )


if __name__ == "__main__":
    main()
