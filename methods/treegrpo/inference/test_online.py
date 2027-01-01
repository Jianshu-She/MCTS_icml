import unittest
from dataclasses import replace

from agent_tree import ONLINE, TREE30, TURNS, decode
from test_agent_tree import Engine, lookup


class ReverseEngine(Engine):
    def step(self):
        self.live = dict(reversed(self.live.items()))
        return super().step()


class OnlineTest(unittest.TestCase):
    def run_tree(self, lengths, probability, engine_type=Engine):
        engine = engine_type(lengths)
        layout = replace(ONLINE, probability=probability)
        result = decode(
            "online",
            7,
            [65],
            engine,
            str.encode,
            lookup,
            layout=layout,
            order=lambda *_: self.fail("Online must never draw retrospective fork orders"),
        )
        self.assertEqual(len(result["answers"]), 6 + result["early_forks"])
        self.assertEqual(result["eligible"], [k + 1 for k in lengths])
        for event, (tree, slot, depth) in engine.history:
            if event == "start" and slot:
                # All these fake children answer on their first generation.
                self.assertEqual((slot - 1) // 2, depth)
                self.assertEqual(engine.starts[tree, slot, depth][0], engine.starts[tree, 0, depth][0])
                self.assertLess(
                    engine.history.index(("start", (tree, slot, depth))),
                    engine.history.index(("end", (tree, 0, depth))),
                )
        return result, engine

    def test_no_padding_on_short_roots(self):
        r, _ = self.run_tree([0] * 6, 1)
        self.assertEqual(r["fork_depths"], [0] * 12)
        self.assertEqual(len(r["answers"]), 18)
        r, _ = self.run_tree([3] * 6, 0)
        self.assertEqual(r["fork_depths"], [])
        self.assertEqual(len(r["answers"]), 6)

    def test_all_states_including_last(self):
        r, e = self.run_tree([TURNS] * 6, 1)
        self.assertEqual(len(r["answers"]), 54)
        self.assertEqual(r["fork_roots"], [i for i in range(6) for _ in range(8)])
        self.assertEqual(r["fork_depths"], [0, 0, 1, 1, 2, 2, 3, 3] * 6)
        for tree in range(6):
            for d in range(4):
                self.assertEqual(len({e.starts[tree, slot, d][1] for slot in (0, 2 * d + 1, 2 * d + 2)}), 3)

    def test_completion_order_does_not_change_forks_or_seeds(self):
        lengths = [2, 0, 3, 1, 2, 3]
        a, first = self.run_tree(lengths, 0.5)
        b, second = self.run_tree(lengths, 0.5, ReverseEngine)
        self.assertTrue(0 < a["early_forks"] < sum(a["eligible"]) * 2)
        self.assertEqual(a, b)
        self.assertEqual(first.starts, second.starts)

    def test_invalid_probability_and_mode(self):
        for p in [-1, 2, float("nan")]:
            with self.assertRaises(ValueError):
                replace(ONLINE, probability=p)
        for mode, layout in [("online", TREE30), ("stream", ONLINE), ("batch", ONLINE)]:
            with self.assertRaises(ValueError):
                decode(mode, 7, [65], Engine([1] * 6), str.encode, lookup, layout=layout)
