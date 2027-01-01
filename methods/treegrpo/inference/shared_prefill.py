"""Share identical agent turn prompts on the pinned synchronous vLLM V0 engine."""

from copy import copy
from time import time


class SharedPrefill:
    """Run one prefill per identical waiting prompt and sample each suffix separately.

    The ReAct boundary is *after* an observation. There is no live parent KV table
    for that new input until the first prefill. Fork inside the sampler, before
    the first output token is appended or an immediate EOS frees the leader.
    """

    def __init__(self, engine, allowed):
        import vllm
        from vllm.model_executor.layers.sampler import Sampler

        config = engine.scheduler_config
        if (
            vllm.__version__ != "0.8.5"
            or engine.parallel_config.world_size != 1
            or engine.model_config.use_async_output_proc
            or config.is_multi_step
            or config.chunked_prefill_enabled
            or engine.vllm_config.speculative_config is not None
        ):
            raise RuntimeError("Shared prefill requires synchronous single-GPU vLLM 0.8.5 V0 without chunking")
        self.engine = engine
        self.scheduler = engine.scheduler[0]
        self.runner = engine.model_executor.driver_worker.model_runner
        self.sampler = Sampler()
        self.allowed = allowed
        self.mask = None
        self.prompts = {}
        self.waiting = {}
        self.pending = []
        self.reset()
        self.hook = self.runner.sampler.register_forward_pre_hook(self.capture, with_kwargs=True)

    def reset(self):
        if self.prompts or self.waiting or self.pending:
            raise RuntimeError("Unfinished shared prefills")
        self.prefills = self.forks = 0

    def attach(self, ids, request, seed):
        if ids not in self.prompts:
            return False
        self.prompts[ids].append((request, seed))
        return True

    def track(self, ids, request):
        group = self.scheduler.waiting[-1]
        if group.request_id != request or ids in self.prompts:
            raise RuntimeError("Unexpected vLLM waiting queue")
        self.prompts[ids] = []
        self.waiting[group.first_seq.seq_id] = (group, ids)

    def capture(self, module, args, kwargs):
        import torch

        logits = kwargs["logits"]
        # Equivalent to allowed_token_ids, applied to all rows in a single
        # operation instead of rebuilding a 151k-ID set and masking per request.
        if self.mask is None:
            self.mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
            self.mask[self.allowed] = False
        logits.masked_fill_(self.mask, float("-inf"))
        if not self.waiting:
            return
        for item in kwargs["sampling_metadata"].seq_groups:
            if not item.is_prompt:
                continue
            (seq_id,) = item.seq_ids
            if seq_id not in self.waiting:
                raise RuntimeError("Unexpected prefill or preemption in shared decoding")
            group, ids = self.waiting.pop(seq_id)
            self.prefills += 1
            for request, seed in self.prompts.pop(ids):
                child = self.fork(group, request, seed)
                self.pending.append((child, item.sample_indices[0]))
        if self.pending:
            # Take one copy before the leader's sampler mutates logits in place.
            self.logits = torch.stack([logits[index] for _, index in self.pending])

    def fork(self, group, request, seed):
        from vllm.sequence import Sequence, SequenceGroup, SequenceStatus

        parent = group.first_seq
        seq = Sequence(next(self.engine.seq_counter), parent.inputs, parent.block_size, parent.eos_token_id)
        seq.data.update_num_computed_tokens(seq.get_len())
        seq.status = SequenceStatus.RUNNING
        self.scheduler.fork_seq(parent, seq)
        self.scheduler.block_manager.get_num_cached_tokens(seq)
        params = copy(group.sampling_params)
        params.seed = seed
        return SequenceGroup(request, [seq], time(), params)

    def sample(self):
        import torch
        from vllm.model_executor.sampling_metadata import SamplingMetadata
        from vllm.sequence import SequenceGroupMetadata

        if not self.pending:
            return []
        groups = [g for g, _ in self.pending]
        self.pending.clear()
        self.forks += len(groups)
        logits, self.logits = self.logits, None
        generators = self.runner.get_generators()
        # The first draw must initialize the runner's persistent RNG for each
        # new request. Later decode steps will consume that same generator.
        metadata = [
            SequenceGroupMetadata(
                request_id=g.request_id,
                is_prompt=True,
                seq_data={g.first_seq.seq_id: g.first_seq.data},
                sampling_params=g.sampling_params,
                block_tables={},
            )
            for g in groups
        ]
        with torch.inference_mode():
            lengths = [g.first_seq.get_len() for g in groups]
            batch = SamplingMetadata.prepare(
                metadata,
                lengths,
                [1] * len(groups),
                device=logits.device,
                pin_memory=logits.is_cuda,
                generators=generators,
            )
            outputs = self.sampler(logits=logits, sampling_metadata=batch).outputs
        finished = []
        for g, output in zip(groups, outputs, strict=True):
            g.maybe_set_first_scheduled_time(time())
            self.engine.output_processor.process_outputs(g, [output], is_async=False)
            g.maybe_set_first_token_time(time())
            if g.is_finished():
                generators.pop(g.request_id, None)
                seq = g.first_seq
                finished.append((g.request_id, seq.get_output_text_to_return(0, False), seq.get_output_token_ids()))
            else:
                self.scheduler.running.append(g)
        return finished
