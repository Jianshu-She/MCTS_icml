import unittest
from types import SimpleNamespace
from unittest.mock import patch

from paired import COMPARISON, ONLINE_SUITE, measure, normalize, summarize, vote
from test_agent_tree import Engine, lookup


class TestPair(unittest.TestCase):
    def test_online_suite(self):
        tok = SimpleNamespace(encode=lambda text, **kw: text.encode(), apply_chat_template=lambda messages, **kw: [65])
        pairs = []
        for uid, turns in [("a", 1), ("b", 3)]:
            row = {"question": "Example", "answer": "(0, 0)", "id": uid}
            pair = {}
            for mode in ONLINE_SUITE:
                engine = Engine([turns] * 30)
                engine.tok = tok
                engine.reset = lambda: None

                def diagnostics(engine=engine, turns=turns):
                    count = len(engine.starts)
                    return {
                        "requests": count,
                        "prefills": 1 + turns,
                        "shared_forks": count - 1 - turns,
                        "engine_steps": count,
                    }

                engine.diagnostics = diagnostics
                pair[mode] = measure(engine, lookup, lambda: None, row, mode, ONLINE_SUITE)
            pairs.append(pair)
        metrics = summarize(pairs, ["a", "b"], ONLINE_SUITE)
        self.assertIn("hotpotqa/online_vote_em", metrics)
        self.assertEqual(metrics["hotpotqa/online_any_em"], 1)
        self.assertNotIn("hotpotqa/online_maj@30", metrics)
        self.assertEqual(metrics["diagnostics/online_late_forks"], 0)
        self.assertLess(metrics["diagnostics/online_width_min"], metrics["diagnostics/online_width_max"])
        for bad in [{"early_forks": -1}, {"shared_forks": 0}, {"requests": 1}, {"fork_roots": []}, {"fork_depths": []}]:
            with self.assertRaises(ValueError):
                summarize([dict(pair, online=pair["online"] | bad)], ["b"], ONLINE_SUITE)

    def test_vote(self):
        self.assertIsNone(vote(["", None], "a"))
        self.assertEqual(vote(["A mouse", "Mouse!", "Paris", None, None, None], "a"), "mouse")
        for uid in ("a", "b", "c"):
            self.assertEqual(vote(["Yes", "No"], uid), vote(["no", "yes"], uid))

    def test_comparison(self):
        tok = SimpleNamespace(encode=lambda text, **kw: text.encode(), apply_chat_template=lambda messages, **kw: [65])
        pair = {}
        row = {"question": "Example", "answer": "(0, 0)", "id": "a"}
        for mode, (_, layout) in COMPARISON.items():
            engine = Engine([2, 1] + [0] * 28)
            engine.tok = tok
            engine.reset = lambda: None
            pair[mode] = measure(engine, lookup, lambda: None, row, mode, COMPARISON)
            self.assertEqual(len(pair[mode]["answers"]), layout.width)
            self.assertEqual(pair[mode]["passed"], 1)
            self.assertEqual(pair[mode]["mean_em"], 1 / layout.width)
        metrics = summarize([pair], ["a"], COMPARISON)
        self.assertEqual(metrics["hotpotqa/iid6_pass@6"], 1)
        self.assertEqual(metrics["hotpotqa/stream30_pass@30"], 1)
        self.assertEqual(metrics["hotpotqa/batch30_maj@30"], metrics["hotpotqa/stream30_maj@30"])
        self.assertEqual(metrics["latency/iid30_mean_s"], pair["iid30"]["latency_s"])
        with self.assertRaises(ValueError):
            summarize([dict(pair, iid30=pair["iid6"])], ["a"], COMPARISON)
        with self.assertRaises(ValueError):
            summarize([dict(pair, iid6=pair["iid6"] | {"fork_depths": [0]})], ["a"], COMPARISON)
        pair["batch30"]["fork_depths"][:2] = [1, 0]
        with self.assertRaises(ValueError):
            summarize([pair], ["a"], COMPARISON)

    def test_majority_and_pass_are_distinct(self):
        engine = Engine([1] * 6)
        engine.tok = SimpleNamespace(encode=lambda text, **kw: [98], apply_chat_template=lambda messages, **kw: [65])
        engine.reset = lambda: None
        row = {"question": "Example", "answer": "Paris", "id": "a"}
        with patch("paired.decode", return_value={"answers": ["The UK", "UK", "Paris", None, None, None]}):
            result = measure(engine, lookup, lambda: None, row, "iid6", COMPARISON)
            self.assertEqual((result["maj"], result["passed"], result["mean_em"]), (0, 1, 1 / 6))
            result = measure(engine, lookup, lambda: None, row | {"answer": "UK"}, "iid6", COMPARISON)
            self.assertEqual((result["maj"], result["passed"], result["mean_em"]), (1, 1, 2 / 6))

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
