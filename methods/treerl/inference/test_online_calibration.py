"""Exercise both the cutoff convention and the fresh sampler without a GPU."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import latency
from online_calibration import fresh_roots, peak, select_prompts, summarize
from test_latency import completion


class CalibrationTests(unittest.TestCase):
    def test_peak_excludes_masked_and_terminal(self):
        self.assertEqual(peak([-3, -4, -10, -20], [False, False, True, False]), 4)
        self.assertEqual(peak([-20], [False]), 0)
        with self.assertRaises(ValueError):
            peak([-3], [])

    def test_upper_tail_and_strict_ties(self):
        stats = summarize(list(range(100)))
        self.assertEqual(stats["thresholds_nats"], {"p50": 49.5, "p95": 4.95})
        self.assertEqual(stats["fork_rates"], {"p50": 0.5, "p95": 0.95})
        self.assertEqual(summarize([1, 1, 1, 2])["fork_rates"]["p95"], 0.25)

    def test_sampler_saves_six_roots_per_prompt(self):
        tok = SimpleNamespace(
            eos_token_id=3,
            get_vocab=lambda: {"a": 0, "answer": 1, "b": 2, "end": 3},
            decode=lambda ids: "answer" if ids == [1] else "a",
            apply_chat_template=lambda messages, **kw: [0],
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(latency, "LLM") as engine:
            folder = Path(tmp)
            data = folder / "train.jsonl"
            data.write_text("".join(json.dumps({"text": str(i)}) + "\n" for i in range(1600)))
            engine.return_value.get_tokenizer.return_value = tok
            outputs = [completion([0, 1, 2, 3], [-0.1, -i, -50, -100]) for i in range(1, 7)]
            engine.return_value.generate.return_value = [SimpleNamespace(outputs=outputs)]
            with patch.object(latency.torch.cuda, "device_count", return_value=1), redirect_stdout(StringIO()):
                stats = fresh_roots("model", data, folder)
            self.assertEqual(stats["prompt_indices"], list(select_prompts(data)))
            self.assertEqual(len(set(stats["prompt_indices"])), 50)
            self.assertEqual(stats["peak_surprisals_nats"], list(range(1, 7)) * 50)
            self.assertEqual(len((folder / "roots.jsonl").read_text().splitlines()), 300)
            self.assertEqual(engine.return_value.generate.call_args.args[1].n, 6)
