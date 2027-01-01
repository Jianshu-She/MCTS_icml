import sys
import unittest
from itertools import count
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from shared_prefill import SharedPrefill


class SharedTest(unittest.TestCase):
    def test_mask_and_coalescing(self):
        manager = SharedPrefill.__new__(SharedPrefill)
        manager.allowed, manager.mask = [0, 2], None
        manager.prompts, manager.waiting, manager.pending = {}, {}, []
        manager.reset()
        manager.scheduler = NS(waiting=[])
        manager.fork = lambda group, request, seed: (group.request_id, request, seed)
        for i in range(2):
            ids = (i, 42)
            self.assertFalse(manager.attach(ids, str(i), 77))
            manager.scheduler.waiting.append(NS(request_id=str(i), first_seq=NS(seq_id=i)))
            manager.track(ids, str(i))
            self.assertTrue(manager.attach(ids, str(i + 2), i + 100))
        with self.assertRaises(RuntimeError):
            manager.reset()
        scores = torch.tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
        groups = [NS(seq_ids=[i], is_prompt=True, sample_indices=[1 - i]) for i in (0, 1)]
        manager.capture(None, (), {"logits": scores, "sampling_metadata": NS(seq_groups=groups)})
        self.assertTrue(torch.isneginf(scores[:, 1]).all())
        self.assertEqual([x for x, _ in manager.pending], [("0", "2", 100), ("1", "3", 101)])
        self.assertEqual(manager.prefills, 2)
        expected = scores.flip(0)
        scores.zero_()
        self.assertTrue(torch.equal(manager.logits, expected))
        self.assertFalse(manager.attach((0, 42), "later", 1))

    def test_fork_and_rng_lifetime(self):
        def make_seq(seq_id, inputs, block_size, eos):
            return NS(
                seq_id=seq_id,
                inputs=inputs,
                block_size=block_size,
                eos_token_id=eos,
                data=Mock(),
                get_len=lambda: 3,
                get_output_text_to_return=lambda *_: "",
                get_output_token_ids=lambda: [eos],
            )

        def group(request, seqs, now, params):
            return NS(
                request_id=request,
                first_seq=seqs[0],
                sampling_params=params,
                maybe_set_first_scheduled_time=Mock(),
                maybe_set_first_token_time=Mock(),
                is_finished=lambda: request == "eos",
            )

        def prepare(metadata, lengths, queries, device, pin_memory, generators):
            for entry in metadata:
                self.assertTrue(entry.is_prompt)
                generators[entry.request_id] = torch.Generator().manual_seed(entry.sampling_params.seed)

        fake = {
            "vllm.sequence": NS(
                Sequence=make_seq, SequenceGroup=group, SequenceStatus=NS(RUNNING=1), SequenceGroupMetadata=NS
            ),
            "vllm.model_executor.sampling_metadata": NS(SamplingMetadata=NS(prepare=prepare)),
        }
        manager = SharedPrefill.__new__(SharedPrefill)
        manager.engine = NS(seq_counter=count(10), output_processor=Mock())
        manager.scheduler = Mock(running=[])
        manager.forks = 0
        manager.logits = torch.ones(2, 4)
        manager.sampler = Mock(return_value=NS(outputs=[1, 2]))
        generators = {}
        manager.runner = NS(get_generators=lambda: generators)
        parent = group("original", [make_seq(1, {}, 16, 3)], 0, NS(seed=34))
        with patch.dict(sys.modules, fake):
            manager.pending = [(manager.fork(parent, "eos", 55), 0), (manager.fork(parent, "live", 66), 0)]
            self.assertEqual(manager.sample(), [("eos", "", [3])])
        self.assertEqual(parent.sampling_params.seed, 34)
        self.assertEqual(set(generators), {"live"})
        self.assertEqual(generators["live"].initial_seed(), 66)
        self.assertEqual(manager.scheduler.fork_seq.call_count, 2)
        self.assertEqual([g.request_id for g in manager.scheduler.running], ["live"])
        manager.scheduler.running[0].first_seq.data.update_num_computed_tokens.assert_called_once_with(3)
        self.assertEqual(manager.forks, 2)
