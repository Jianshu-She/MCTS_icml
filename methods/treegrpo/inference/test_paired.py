import unittest
from types import SimpleNamespace
from unittest.mock import patch

from paired import measure, normalize, summarize
from test_agent_tree import Engine, lookup


class TestPair(unittest.TestCase):
    def pair(self):
        tok = SimpleNamespace(encode=lambda text, **kw: text.encode(), apply_chat_template=lambda messages, **kw: [65])
        pair = {}
        for mode in ("batch", "stream"):
            engine = Engine([2, 1])
            engine.tok = tok
            engine.reset = lambda: None
            row = {"question": "Example", "answer": "(0, 1)", "id": "a"}
            with patch("paired.time.perf_counter", side_effect=[2, 5]):
                pair[mode] = measure(engine, lookup, lambda: None, row, mode)
        return pair

    def test_scoring_and_timing(self):
        self.assertEqual(normalize("The Eiffel-Tower!"), "eiffeltower")
        metrics = summarize([self.pair()], ["a"])
        for mode in ("batch", "stream"):
            self.assertEqual(metrics[f"hotpotqa/{mode}_mean_em"], 1 / 6)
            self.assertEqual(metrics[f"latency/{mode}_median_s"], 3)
            self.assertEqual(metrics[f"searches/{mode}_mean"], 3)

    def test_bad_record(self):
        pair = self.pair()
        for bad in [{"id": "b"}, {"fork_depths": [5] * 4}, {"answers": []}, {"latency_s": float("nan")}]:
            with self.assertRaises(ValueError):
                summarize([dict(pair, stream=pair["stream"] | bad)], ["a"])
