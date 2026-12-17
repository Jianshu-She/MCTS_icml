#!/usr/bin/env python3
"""Evaluate one checkpoint with flat generation and label-free EPTree voting.

7B copy of inference/evaluate_checkpoint.py: --min-p on the EPTree root and branch
SamplingParams (flat stays greedy), --skip-shadow-charge, and summary keys min_p,
shadow_charge_skipped, data_sha256. Everything else is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

os.environ.setdefault("VLLM_USE_V1", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]  # repository root (openrlhf/)
sys.path.insert(0, str(REPO_ROOT))

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from openrlhf.trainer.ppo_utils.tree_node import TreeNode
from openrlhf.utils.math_verifier import equivalent, extract_answer, is_correct


@dataclass
class GeneratedNode:
    node: TreeNode
    generated_tokens: int
    prompt_tokens: int
    finish_reason: str | None


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def chosen_logprobs(output) -> list[float]:
    values = []
    for token_id, token_logprobs in zip(output.token_ids, output.logprobs):
        item = token_logprobs.get(token_id)
        if item is None:
            item = next(iter(token_logprobs.values()))
        values.append(float(item.logprob))
    return values


def full_path_logprob(node: TreeNode) -> tuple[float, int]:
    total = sum(node.log_prob_list)
    length = len(node.log_prob_list)
    current = node
    while current.parent_node is not None:
        parent = current.parent_node
        split = int(current.parent_node_split_idx)
        total += sum(parent.log_prob_list[:split])
        length += split
        current = parent
    return total, length


def majority_vote(nodes: list[GeneratedNode]) -> dict[str, Any]:
    candidates = []
    for generated in nodes:
        answer = extract_answer(generated.node.total_str)
        total_lp, token_count = full_path_logprob(generated.node)
        candidates.append(
            {
                "answer": answer,
                "response": generated.node.total_str,
                "mean_logprob": total_lp / max(token_count, 1),
                "path_tokens": token_count,
            }
        )

    clusters: list[dict[str, Any]] = []
    for candidate in candidates:
        if not candidate["answer"]:
            continue
        for cluster in clusters:
            if equivalent(candidate["answer"], cluster["answer"]):
                cluster["members"].append(candidate)
                break
        else:
            clusters.append({"answer": candidate["answer"], "members": [candidate]})

    if not clusters:
        best = max(candidates, key=lambda item: item["mean_logprob"])
        return {
            "answer": best["answer"],
            "response": best["response"],
            "votes": 0,
            "candidate_answers": [item["answer"] for item in candidates],
        }

    for cluster in clusters:
        cluster["tie_score"] = mean(
            item["mean_logprob"] for item in cluster["members"]
        )
    winner = max(clusters, key=lambda item: (len(item["members"]), item["tie_score"]))
    best = max(winner["members"], key=lambda item: item["mean_logprob"])
    return {
        "answer": winner["answer"],
        "response": best["response"],
        "votes": len(winner["members"]),
        "candidate_answers": [item["answer"] for item in candidates],
    }


def encode_questions(tokenizer, rows, prompt_max_len: int) -> list[list[int]]:
    encoded = []
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["Question"]}],
            tokenize=True,
            add_generation_prompt=True,
        )
        encoded.append(list(ids[-prompt_max_len:]))
    return encoded


def flat_inference(
    llm,
    prompt_ids,
    max_tokens: int,
    allowed_token_ids: list[int],
):
    """Return exactly one greedy autoregressive answer per problem."""
    params = SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
        min_tokens=1,
        n=1,
        allowed_token_ids=allowed_token_ids,
    )
    outputs = llm.generate(
        prompt_token_ids=prompt_ids, sampling_params=params, use_tqdm=False
    )
    results = [
        {
            "response": request.outputs[0].text,
            "answer": extract_answer(request.outputs[0].text),
            "generated_tokens": len(request.outputs[0].token_ids),
            "prompt_tokens": len(request.prompt_token_ids),
            "finish_reason": request.outputs[0].finish_reason,
            "hit_token_cap": len(request.outputs[0].token_ids) >= max_tokens,
        }
        for request in outputs
    ]
    return results


def charge_flat_to_tree_token_budget(
    llm,
    prompt_ids: list[list[int]],
    flat_results: list[dict[str, Any]],
    tree_results: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    allowed_token_ids: list[int],
) -> None:
    """Burn discarded flat continuations to exactly match tree output tokens.

    The reported flat answer remains the single greedy completion generated by
    :func:`flat_inference`. These continuations are deliberately never decoded,
    voted, verified, or otherwise used for answer selection. ``ignore_eos`` and
    equal ``min_tokens``/``max_tokens`` make the accounting exact rather than an
    expectation over variable-length completions.
    """
    shadow_prompts: list[list[int]] = []
    shadow_params: list[SamplingParams] = []
    shadow_mapping: list[int] = []
    for problem_idx, (ids, flat_result, tree_result) in enumerate(
        zip(prompt_ids, flat_results, tree_results)
    ):
        remaining = tree_result["generated_tokens"] - flat_result["generated_tokens"]
        if remaining < 0:
            raise RuntimeError(
                "The flat answer used more output tokens than its tree budget: "
                f"problem={problem_idx} flat={flat_result['generated_tokens']} "
                f"tree={tree_result['generated_tokens']}"
            )
        while remaining:
            chunk = min(max_tokens, remaining)
            shadow_prompts.append(ids)
            shadow_params.append(
                SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=chunk,
                    min_tokens=chunk,
                    ignore_eos=True,
                    n=1,
                    allowed_token_ids=allowed_token_ids,
                )
            )
            shadow_mapping.append(problem_idx)
            remaining -= chunk

    charged_by_problem = [0] * len(flat_results)
    sequences_by_problem = [0] * len(flat_results)
    if shadow_prompts:
        shadows = llm.generate(
            prompt_token_ids=shadow_prompts,
            sampling_params=shadow_params,
            use_tqdm=False,
        )
        for request, problem_idx, params in zip(
            shadows, shadow_mapping, shadow_params
        ):
            generated = len(request.outputs[0].token_ids)
            if generated != params.max_tokens:
                raise RuntimeError(
                    "Flat budget continuation did not consume its exact allocation: "
                    f"problem={problem_idx} generated={generated} "
                    f"expected={params.max_tokens}"
                )
            charged_by_problem[problem_idx] += generated
            sequences_by_problem[problem_idx] += 1

    for problem_idx, (flat_result, tree_result) in enumerate(
        zip(flat_results, tree_results)
    ):
        flat_result["shadow_generated_tokens"] = charged_by_problem[problem_idx]
        flat_result["shadow_sequences"] = sequences_by_problem[problem_idx]
        flat_result["charged_generated_tokens"] = (
            flat_result["generated_tokens"] + charged_by_problem[problem_idx]
        )
        flat_result["token_budget_difference"] = (
            flat_result["charged_generated_tokens"]
            - tree_result["generated_tokens"]
        )
        if flat_result["token_budget_difference"] != 0:
            raise RuntimeError(
                "Flat/tree generated-token budgets differ after charging: "
                f"problem={problem_idx} "
                f"difference={flat_result['token_budget_difference']}"
            )


def tree_inference(
    llm,
    tokenizer,
    prompt_ids: list[list[int]],
    *,
    m: int,
    n: int,
    l: int,
    t: int,
    node_max_tokens: int,
    temperature: float,
    top_p: float,
    allowed_token_ids: list[int],
    min_p: float = 0.0,
) -> list[dict[str, Any]]:
    """Batched, label-free version of TreeRL's entropy-guided rollout."""
    params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        max_tokens=node_max_tokens,
        min_tokens=1,
        n=1,
        logprobs=1,
        skip_special_tokens=False,
        stop_token_ids=[tokenizer.eos_token_id],
        allowed_token_ids=allowed_token_ids,
    )

    tree_lists: list[list[list[GeneratedNode]]] = [
        [[] for _ in range(m)] for _ in prompt_ids
    ]
    root_prompts = []
    root_mapping = []
    for problem_idx, ids in enumerate(prompt_ids):
        for tree_idx in range(m):
            root_prompts.append(ids)
            root_mapping.append((problem_idx, tree_idx))

    root_outputs = llm.generate(
        prompt_token_ids=root_prompts, sampling_params=params, use_tqdm=False
    )
    for request, (problem_idx, tree_idx) in zip(root_outputs, root_mapping):
        output = request.outputs[0]
        node = TreeNode(
            tree_idx=tree_idx,
            node_idx=0,
            decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
            token_id_list=list(output.token_ids),
            log_prob_list=chosen_logprobs(output),
            is_end=True,
            finish_reason=output.finish_reason,
            max_length=node_max_tokens,
        )
        tree_lists[problem_idx][tree_idx].append(
            GeneratedNode(
                node,
                len(output.token_ids),
                len(request.prompt_token_ids),
                output.finish_reason,
            )
        )

    for _ in range(l):
        expansion_tasks = []
        for problem_idx, problem_trees in enumerate(tree_lists):
            problem_tasks = []
            for tree_idx, generated_nodes in enumerate(problem_trees):
                entropy_tokens = []
                for generated in generated_nodes:
                    node = generated.node
                    if not all(node.mask):
                        for token_idx in node.get_max_entropy_tokens(top_n=n):
                            entropy_tokens.append(
                                (-node.log_prob_list[token_idx], node.node_idx, token_idx, node)
                            )
                entropy_tokens.sort(key=lambda item: item[0], reverse=True)
                selected = entropy_tokens[:n]
                for _, node_idx, split_idx, node in selected:
                    problem_tasks.append(
                        (problem_idx, tree_idx, node_idx, split_idx, node)
                    )
            # Match the repository manager's ``expansion_tasks * T`` request
            # order while retaining cross-problem batching.
            expansion_tasks.extend(problem_tasks * t)

        if not expansion_tasks:
            break
        branch_prompts = []
        branch_params = []
        runnable_tasks = []
        for task in expansion_tasks:
            problem_idx, _, _, split_idx, node = task
            prefix_ids = node.get_prefix_ids(split_idx)
            remaining_tokens = node_max_tokens - len(prefix_ids)
            if remaining_tokens <= 0:
                continue
            branch_prompts.append(prompt_ids[problem_idx] + prefix_ids)
            branch_params.append(
                SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                    max_tokens=remaining_tokens,
                    min_tokens=1,
                    n=1,
                    logprobs=1,
                    skip_special_tokens=False,
                    stop_token_ids=[tokenizer.eos_token_id],
                    allowed_token_ids=allowed_token_ids,
                )
            )
            runnable_tasks.append(task)
        if not runnable_tasks:
            break
        branch_outputs = llm.generate(
            prompt_token_ids=branch_prompts,
            sampling_params=branch_params,
            use_tqdm=False,
        )
        for request, task in zip(branch_outputs, runnable_tasks):
            problem_idx, tree_idx, parent_idx, split_idx, parent = task
            output = request.outputs[0]
            node = TreeNode(
                tree_idx=tree_idx,
                node_idx=len(tree_lists[problem_idx][tree_idx]),
                decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
                token_id_list=list(output.token_ids),
                log_prob_list=chosen_logprobs(output),
                is_end=True,
                parent_node=parent,
                parent_node_idx=parent_idx,
                parent_node_split_idx=split_idx,
                finish_reason=output.finish_reason,
                max_length=node_max_tokens,
            )
            parent.add_child(node, split_idx)
            path_tokens = len(node.aggregate_token_ids) + len(node.token_id_list)
            if path_tokens > node_max_tokens:
                raise RuntimeError(
                    "Tree inference response path exceeded its token cap: "
                    f"{path_tokens} > {node_max_tokens}"
                )
            tree_lists[problem_idx][tree_idx].append(
                GeneratedNode(
                    node,
                    len(output.token_ids),
                    len(request.prompt_token_ids),
                    output.finish_reason,
                )
            )

    results = []
    for problem_trees in tree_lists:
        generated = [node for tree in problem_trees for node in tree]
        vote = majority_vote(generated)
        path_lengths = [full_path_logprob(node.node)[1] for node in generated]
        cap_hits = sum(length >= node_max_tokens for length in path_lengths)
        vote.update(
            {
                "generated_tokens": sum(node.generated_tokens for node in generated),
                "prompt_tokens": sum(node.prompt_tokens for node in generated),
                "generated_sequences": len(generated),
                "path_cap_hits": cap_hits,
                "path_cap_hit_rate": cap_hits / max(len(generated), 1),
                "max_path_tokens": max(path_lengths, default=0),
            }
        )
        results.append(vote)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", choices=["chain", "tree"], required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--data", default="datasets/eval/minimal_math500.jsonl")
    parser.add_argument("--output-dir", default="results/minimal_2x2")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=20250906)
    parser.add_argument("--prompt-max-len", type=int, default=1024)
    parser.add_argument("--node-max-tokens", type=int, default=1024)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--l", type=int, default=1)
    parser.add_argument("--t", type=int, default=2)
    parser.add_argument("--tree-temperature", type=float, default=1.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--skip-shadow-charge", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    data_sha256 = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    rows = read_jsonl(Path(args.data), args.limit)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    allowed_token_ids = list(range(len(tokenizer)))
    prompt_ids = encode_questions(tokenizer, rows, args.prompt_max_len)
    sequences_per_tree = args.m * (1 + args.n * args.t * args.l)

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        tensor_parallel_size=1,
        dtype="bfloat16",
        seed=args.seed,
        max_model_len=4096,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
    )
    stage_start = time.monotonic()
    print(f"[eval] flat answer generation: {len(rows)} problems", flush=True)
    flat = flat_inference(
        llm,
        prompt_ids,
        args.node_max_tokens,
        allowed_token_ids,
    )
    print(
        f"[eval] flat answers done in {time.monotonic() - stage_start:.1f}s; "
        "starting EPTree generation",
        flush=True,
    )
    stage_start = time.monotonic()
    tree = tree_inference(
        llm,
        tokenizer,
        prompt_ids,
        m=args.m,
        n=args.n,
        l=args.l,
        t=args.t,
        node_max_tokens=args.node_max_tokens,
        temperature=args.tree_temperature,
        top_p=args.top_p,
        allowed_token_ids=allowed_token_ids,
        min_p=args.min_p,
    )
    unexpected_tree_sizes = [
        (idx, item["generated_sequences"])
        for idx, item in enumerate(tree)
        if item["generated_sequences"] != sequences_per_tree
    ]
    if unexpected_tree_sizes:
        raise RuntimeError(
            "EPTree did not produce its configured number of responses: "
            f"expected={sequences_per_tree} examples={unexpected_tree_sizes[:5]}"
        )
    tree_tokens = sum(item["generated_tokens"] for item in tree)
    print(
        f"[eval] EPTree done in {time.monotonic() - stage_start:.1f}s "
        f"({tree_tokens} sampled output tokens); matching flat charge",
        flush=True,
    )
    stage_start = time.monotonic()
    if args.skip_shadow_charge:
        # The shadow stage runs after both answers are fixed; skipping it cannot change a graded answer.
        for flat_result in flat:
            flat_result["shadow_sequences"] = None
            flat_result["shadow_generated_tokens"] = None
            flat_result["charged_generated_tokens"] = None
            flat_result["token_budget_difference"] = None
        print("[eval] flat token charge skipped (--skip-shadow-charge)", flush=True)
    else:
        charge_flat_to_tree_token_budget(
            llm,
            prompt_ids,
            flat,
            tree,
            max_tokens=args.node_max_tokens,
            temperature=args.tree_temperature,
            top_p=args.top_p,
            allowed_token_ids=allowed_token_ids,
        )
        print(
            f"[eval] flat token charge matched in "
            f"{time.monotonic() - stage_start:.1f}s",
            flush=True,
        )
    skip = args.skip_shadow_charge

    predictions = []
    for row, flat_result, tree_result in zip(rows, flat, tree):
        gold = row["Answer"]
        flat_result["correct"] = is_correct(flat_result["answer"], gold)
        tree_result["correct"] = is_correct(tree_result["answer"], gold)
        predictions.append(
            {
                "id": row.get("unique_id"),
                "question": row["Question"],
                "gold": gold,
                "flat": flat_result,
                "tree": tree_result,
            }
        )

    count = len(predictions)
    summary = {
        "method": args.method,
        "step": args.step,
        "model": str(Path(args.model).resolve()),
        "num_examples": count,
        "flat_accuracy": sum(item["flat"]["correct"] for item in predictions) / count,
        "tree_accuracy": sum(item["tree"]["correct"] for item in predictions) / count,
        "flat_correct": sum(item["flat"]["correct"] for item in predictions),
        "tree_correct": sum(item["tree"]["correct"] for item in predictions),
        "flat_answer_decode_token_cap": args.node_max_tokens,
        "flat_answer_sequences": 1,
        "flat_mean_discarded_budget_sequences": None if skip else mean(
            item["flat"]["shadow_sequences"] for item in predictions
        ),
        "tree_generated_sequences_cap": sequences_per_tree,
        "tree_mean_generated_sequences": mean(
            item["tree"]["generated_sequences"] for item in predictions
        ),
        "tree_min_generated_sequences": min(
            item["tree"]["generated_sequences"] for item in predictions
        ),
        "tree_max_generated_sequences": max(
            item["tree"]["generated_sequences"] for item in predictions
        ),
        "flat_mean_generated_tokens": mean(
            item["flat"]["generated_tokens"] for item in predictions
        ),
        "tree_mean_generated_tokens": mean(
            item["tree"]["generated_tokens"] for item in predictions
        ),
        "flat_mean_charged_generated_tokens": None if skip else mean(
            item["flat"]["charged_generated_tokens"] for item in predictions
        ),
        "flat_answer_cap_hit_rate": mean(
            item["flat"]["hit_token_cap"] for item in predictions
        ),
        "mean_generated_token_budget_difference": None if skip else mean(
            item["flat"]["token_budget_difference"] for item in predictions
        ),
        "max_abs_generated_token_budget_difference": None if skip else max(
            abs(item["flat"]["token_budget_difference"])
            for item in predictions
        ),
        "tree_path_cap_hit_rate": mean(
            item["tree"]["path_cap_hit_rate"] for item in predictions
        ),
        "tree_max_observed_path_tokens": max(
            item["tree"]["max_path_tokens"] for item in predictions
        ),
        "tree_parameters": {
            "m": args.m,
            "n": args.n,
            "l": args.l,
            "t": args.t,
            "full_response_token_cap": args.node_max_tokens,
        },
        "flat_answer_temperature": 0,
        "tree_temperature": args.tree_temperature,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "shadow_charge_skipped": skip,
        "data_sha256": data_sha256,
        "tokenizer_vocab_size": len(tokenizer),
        "lm_head_vocab_size": llm.llm_engine.model_config.get_vocab_size(),
        "unassigned_lm_head_tokens_suppressed": (
            llm.llm_engine.model_config.get_vocab_size() - len(tokenizer)
        ),
        "seed": args.seed,
    }
    output_dir = Path(args.output_dir) / args.method / f"step_{args.step:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "predictions.jsonl", predictions)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
