"""CPU evaluation contracts using the real EPTree sampler and synthetic completions."""

import importlib.util
import json
import operator
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import h200

EVAL = h200.Q / "eval"


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


class FakeEngine:
    requests: ClassVar[list[int]] = []

    def __init__(self, model, **kwargs):
        assert kwargs["max_model_len"] == 9216

    def get_tokenizer(self):
        return self

    def __len__(self):
        return 12

    eos_token_id = 0

    def apply_chat_template(self, *args, **kwargs):
        return [1, 2]

    def decode(self, ids, **kwargs):
        return "7\n" * len(ids)

    def generate(self, prompt_token_ids, sampling_params, **kwargs):
        self.requests.append(len(prompt_token_ids))
        results = []
        for i, prompt in enumerate(prompt_token_ids):
            params = sampling_params[i] if isinstance(sampling_params, list) else sampling_params
            assert params.max_tokens + len(prompt) == 8194
            assert params.temperature == 1.2 and params.top_p == 0.95 and params.min_p == 0
            logprobs = [{7: SimpleNamespace(logprob=-float(j))} for j in range(5)]
            output = SimpleNamespace(token_ids=[7] * 5, finish_reason="stop", logprobs=logprobs)
            results.append(SimpleNamespace(finished=True, prompt_token_ids=prompt, outputs=[output]))
        return results


class ValidationTest(unittest.TestCase):
    def setUp(self):
        for name in (
            "evaluate_h200",
            "evaluate_m7",
            "openrlhf.utils.math_verifier",
            "openrlhf.trainer.ppo_utils.tree_node",
            "transformers",
            "vllm",
        ):
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
        self.val = module("evaluate_h200", EVAL / "evaluate_h200.py")

    def test_scoring(self):
        score = self.val.score
        self.assertEqual(score([""] * 30, "7", operator.eq)["maj_at_30"], 0)
        self.assertEqual(score(["7"] * 30, "7", operator.eq)["maj_at_30"], 1)
        mixed = ["7"] * 15 + ["8"] * 15
        first = score(mixed, "7", operator.eq)
        self.assertEqual(first["mean_at_30"], 0.5)
        self.assertAlmostEqual(first["maj_at_30"] + score(mixed, "8", operator.eq)["maj_at_30"], 1)
        with self.assertRaises(ValueError):
            score(mixed[:-1], "7", operator.eq)

    @patch.dict(os.environ, VLLM_USE_V1="0")
    def test_pair(self):
        with patch.object(sys, "path", sys.path.copy()), tempfile.TemporaryDirectory() as tmp:
            src = h200.Q.parent / "openrlhf"
            module("openrlhf.utils.math_verifier", src / "utils/math_verifier.py")
            module("openrlhf.trainer.ppo_utils.tree_node", src / "trainer/ppo_utils/tree_node.py")
            sys.modules["transformers"] = SimpleNamespace(AutoTokenizer=None)
            sys.modules["vllm"] = SimpleNamespace(__version__="0.8.5", SamplingParams=SimpleNamespace, LLM=FakeEngine)
            module("evaluate_m7", EVAL / "evaluate_m7.py")
            dest = Path(tmp)
            rows = [{"unique_id": str(i), "Question": "Q", "Answer": str(i + 7)} for i in range(2)]
            FakeEngine.requests.clear()
            for name in self.val.MODES:
                self.val.generate(name, "model", rows, {"temperature": 1.2, "top_p": 0.95, "min_p": 0}, dest)
            self.assertEqual(FakeEngine.requests, [60, 12, 48])
            metrics, _, table = self.val.summarize(rows, dest)
            self.assertEqual(len(table), 2)
            for name in self.val.MODES:
                self.assertEqual(metrics[f"math500/{name}_mean_at_30"], 0.5)
                self.assertEqual(metrics[f"math500/{name}_maj_at_30"], 0.5)
                self.assertEqual(metrics[f"math500/{name}_generated_tokens"], 150)
            bad = dest / "tree30.jsonl"
            bad.write_text(json.dumps({"id": "different"}) + "\n")
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                self.val.summarize(rows, dest)
