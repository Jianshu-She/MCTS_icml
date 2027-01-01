"""vLLM on GPU 0 and a single retrieval worker on GPU 1, within Slurm's allocation."""

import json
from itertools import count

import numpy as np
from shared_prefill import SharedPrefill
from wiki_inputs import PASSAGES, vector_blocks


class AgentEngine:
    def __init__(self, path, seed, max_num_seqs=8, *, share=False):
        from vllm import LLM

        self.llm = LLM(
            model=str(path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            seed=seed,
            max_num_seqs=max_num_seqs,
            max_model_len=4596,
            max_seq_len_to_capture=4596,
            disable_async_output_proc=True,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.82,
            generation_config="vllm",
        )
        self.engine = self.llm.llm_engine
        self.tok = self.llm.get_tokenizer()
        self.allowed = sorted(set(self.tok.get_vocab().values()))
        self.serial = count()
        self.live = {}
        self.shared = SharedPrefill(self.engine, self.allowed) if share else None
        self.steps = self.requests = 0

    def reset(self):
        if self.live or self.engine.has_unfinished_requests() or not self.engine.reset_prefix_cache():
            raise RuntimeError("Engine has pending paths or failed to clear the prefix cache")
        if self.shared:
            self.shared.reset()
        self.steps = self.requests = 0

    def diagnostics(self):
        stats = {"engine_steps": self.steps, "requests": self.requests}
        if self.shared:
            if self.shared.prefills + self.shared.forks != self.requests or self.live:
                raise RuntimeError("Incomplete native request accounting")
            stats.update(prefills=self.shared.prefills, shared_forks=self.shared.forks)
        return stats

    def start(self, path, seed):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        request = str(next(self.serial))
        self.requests += 1
        self.live[request] = path.key
        if self.shared and self.shared.attach(path.ids, request, seed):
            return
        params = SamplingParams(
            n=1,
            temperature=1.0,
            top_p=1.0,
            max_tokens=500,
            seed=seed,
            stop=["</search>", "</answer>"],
            include_stop_str_in_output=True,
            allowed_token_ids=None if self.shared else self.allowed,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        self.engine.add_request(request, {"prompt_token_ids": list(path.ids)}, params)
        if self.shared:
            self.shared.track(path.ids, request)

    def step(self):
        self.steps += 1
        results = self.engine.step()
        if self.shared and self.shared.pending:
            for request, text, ids in self.shared.sample():
                yield self.live.pop(request), text, ids
        for result in results:
            if result.finished:
                (sample,) = result.outputs
                if sample.finish_reason not in ("stop", "length") or not sample.token_ids:
                    raise RuntimeError(f"Unusable vLLM response: {sample.finish_reason}")
                yield self.live.pop(result.request_id), sample.text, sample.token_ids
        if self.shared and self.live and not self.engine.has_unfinished_requests():
            raise RuntimeError("Shared requests remain after the vLLM queue drained")


def top_three(shards, embeddings):
    """The global top three must be in the union of each shard's top three."""
    scores, ids = [], []
    for offset, index in shards:
        values, rows = index.search(embeddings, 3)
        if (rows < 0).any() or not np.isfinite(values).all():
            raise RuntimeError("Invalid FAISS search results")
        scores.append(values)
        ids.append(rows + offset)
    order = np.argsort(-np.hstack(scores), axis=1, kind="stable")[:, :3]
    return np.take_along_axis(np.hstack(ids), order, axis=1)


class Wikipedia:
    """Create and call on the same worker thread. Search every vector with FlatIP."""

    def __init__(self, root):
        import faiss
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.cuda.set_device(1)
        self.encoder = AutoModel.from_pretrained(root / "encoder", local_files_only=True).eval().half().to("cuda:1")
        self.tokenizer = AutoTokenizer.from_pretrained(root / "encoder", local_files_only=True)
        self.offsets = np.fromfile(root / "corpus/offsets.u64", dtype=np.uint64)
        self.corpus = np.memmap(root / "corpus/passages.jsonl", dtype=np.uint8, mode="r")
        if len(self.offsets) != PASSAGES + 1 or self.offsets[-1] != len(self.corpus):
            raise ValueError("Invalid passage offsets")

        # Keep the entire fp16 index resident (~30 GiB). Bounded FlatIP shards
        # limit temporary fp32 conversion space on a 40 GiB A100.
        self.resources = faiss.StandardGpuResources()
        self.resources.setTempMemory(512 * 2**20)
        options = faiss.GpuIndexFlatConfig()
        options.device = 1
        options.useFloat16 = True
        self.shards = []
        for offset, values in vector_blocks([root / "index/part_aa", root / "index/part_ab"]):
            index = faiss.GpuIndexFlatIP(self.resources, values.shape[1], options)
            index.add(values)
            self.shards.append((offset, index))
        if sum(index.ntotal for _, index in self.shards) != PASSAGES:
            raise RuntimeError("Incomplete GPU index")

    def passages(self, rows):
        docs = []
        for rank, row in enumerate(rows, 1):
            start, end = self.offsets[row : row + 2]
            doc = json.loads(self.corpus[start:end].tobytes())
            if int(doc["id"]) != row:
                raise ValueError("Wikipedia document ID does not match the vector row")
            title, _, body = doc["contents"].partition("\n")
            docs.append(f"Doc {rank}(Title: {title}) {body}")
        return "\n".join(docs)

    def search(self, queries):
        import torch

        inputs = self.tokenizer(
            ["query: " + q for q in queries], padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to("cuda:1")
        with torch.inference_mode():
            hidden = self.encoder(**inputs).last_hidden_state
            mask = inputs.attention_mask[..., None]
            pooled = hidden.masked_fill(~mask.bool(), 0).sum(1) / mask.sum(1)
            embeddings = torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy()
        return [self.passages(rows) for rows in top_three(self.shards, embeddings)]
