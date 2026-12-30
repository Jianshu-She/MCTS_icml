import unittest
from collections import Counter
from concurrent.futures import Future
from itertools import permutations, product

from agent_tree import IID6, IID30, TREE30, TURNS, decode


class Engine:
    """Finish one request per tick, with controllable root lengths."""

    def __init__(self, lengths):
        self.lengths = lengths
        self.live = {}
        self.starts = {}
        self.history = []

    def start(self, path, seed):
        key = (*path.key, path.depth)
        assert key not in self.starts
        self.starts[key] = path.ids, seed
        self.live[path.key] = path
        self.history.append(("start", key))

    def step(self):
        key = next(iter(self.live))
        path = self.live.pop(key)
        done = path.slot or path.depth >= self.lengths[path.tree]
        text = f"<answer>{key}</answer>" if done else "<search>x</search>"
        self.history.append(("end", (*key, path.depth)))
        return [(key, text, [98])]


def lookup(queries):
    future = Future()
    future.set_result(["passages " + q for q in queries])
    return future


class TestAgentTree(unittest.TestCase):
    def test_tree30_pairs_siblings_and_preserves_depth_on_early_stop(self):
        def sites(seed, tree, site):
            return [3, 2, 0, 1] if site == 1 else [1, 0, 3, 2]

        engines = [Engine([3, 2, 0, 3, 1, 2]) for _ in range(2)]
        for mode, engine in zip(("batch", "stream"), engines, strict=True):
            result = decode(mode, 42, [65], engine, str.encode, lookup, layout=TREE30, order=sites)
            self.assertEqual(len(result["answers"]), 30)
            depths = result["fork_depths"]
            self.assertEqual(depths[:12], [3, 3, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0])
            self.assertEqual(len(depths), 24)
            for tree in range(6):
                for j in (1, 3):
                    depth = depths[4 * tree + j - 1]
                    ids, seed = engine.starts[tree, j, depth]
                    self.assertEqual(ids, engine.starts[tree, j + 1, depth][0])
                    self.assertNotEqual(seed, engine.starts[tree, j + 1, depth][1])
        self.assertEqual(engines[0].starts, engines[1].starts)

    def test_iid_independent_roots_share_first_six_seeds(self):
        engines = [Engine([1] * 30) for _ in range(3)]
        for layout, engine in zip((IID6, IID30, TREE30), engines, strict=True):
            result = decode("stream", 42, [65], engine, str.encode, lookup, layout=layout)
            if layout.sites == 0:
                self.assertEqual(result["fork_depths"], [])
                self.assertEqual(result["searches"], layout.roots)
                self.assertEqual(len(result["answers"]), layout.width)
                self.assertEqual(len({engine.starts[i, 0, 0][1] for i in range(layout.roots)}), layout.roots)
                self.assertTrue(all(e[0] == "start" for e in engine.history[: layout.roots]))
        for key in engines[0].starts:
            self.assertEqual(engines[0].starts[key], engines[1].starts[key])
            self.assertEqual(engines[0].starts[key], engines[2].starts[key])

    def compare(self, lengths, order):
        engines = [Engine(lengths), Engine(lengths)]
        results = [
            decode(mode, 42, [65], e, str.encode, lookup, order=order)
            for mode, e in zip(("batch", "stream"), engines, strict=True)
        ]
        self.assertEqual(engines[0].starts, engines[1].starts)
        self.assertEqual(results[0] | {"early_forks": results[1]["early_forks"]}, results[1])
        self.assertEqual(len(results[1]["answers"]), 6)
        self.assertEqual(results[1]["searches"], sum(lengths))
        self.assertEqual(results[1]["generated_tokens"], 6 + sum(lengths))
        return engines, results[1]

    def test_duplicates_and_early_answer(self):
        (batch, stream), result = self.compare([3, 0], lambda *_: [1, 3, 2, 0])
        self.assertEqual(result["fork_depths"], [1, 1, 0, 0])
        self.assertEqual(result["early_forks"], 2)
        first = ("start", (0, 1, 1))
        last = ("end", (0, 0, 3))
        self.assertLess(stream.history.index(first), stream.history.index(last))
        self.assertGreater(batch.history.index(first), batch.history.index(last))
        ids, seed = stream.starts[0, 1, 1]
        self.assertIn(b"passages x", bytes(ids))
        self.assertNotEqual(seed, stream.starts[0, 2, 1][1])
        self.assertEqual(ids, stream.starts[0, 0, 1][0])

    def test_final_turn_and_prompt(self):
        for depth in (0, TURNS):
            _, result = self.compare([3, 3], lambda *_, depth=depth: [depth])
            self.assertEqual(result["fork_depths"], [depth] * 4)
            self.assertEqual(result["early_forks"], 4)

    def test_all_ordered_fork_pairs(self):
        for k in range(1, TURNS + 2):
            counts = Counter()
            orders = list(permutations(range(TURNS + 1)))
            for pair in product(orders, repeat=2):
                result = decode(
                    "stream",
                    1,
                    [65],
                    Engine([k - 1] * 2),
                    str.encode,
                    lookup,
                    order=lambda seed, tree, slot, pair=pair: pair[slot - 1],
                )
                counts[tuple(result["fork_depths"][:2])] += 1
            self.assertEqual(counts, {p: len(orders) ** 2 // k**2 for p in product(range(k), repeat=2)})

    def test_failed_search(self):
        def fail(_):
            future = Future()
            future.set_exception(TimeoutError())
            return future

        with self.assertRaises(TimeoutError):
            decode("stream", 0, [65], Engine([1, 1]), str.encode, fail)

    def test_async_observations(self):
        class Delayed(Engine):
            def step(self):
                results = super().step()
                if len(futures) == 1 and self.history[-1] == ("end", (1, 0, 0)):
                    futures[0].set_result(["first"])
                return results

        futures = []

        def submit(_):
            f = Future()
            futures.append(f)
            if len(futures) == 2:
                f.set_result(["second"])
            return f

        engine = Delayed([1, 1])
        decode("stream", 3, [65], engine, str.encode, submit, order=lambda *_: [1, 0])
        for tree, expected in enumerate((b"first", b"second")):
            for slot in range(3):
                ids, _ = engine.starts[tree, slot, 1]
                self.assertEqual(ids[:2], (65, 98))
                self.assertIn(expected, bytes(ids))

    def test_shared_future_preserves_all_waiters(self):
        shared = lookup(["same"])
        result = decode("stream", 7, [65], Engine([1, 1]), str.encode, lambda _: shared)
        self.assertEqual(result["searches"], 2)
        self.assertEqual(result["eligible"], [2, 2])

    def test_batch_groups_queries(self):
        calls = []

        def submit(queries):
            calls.append(queries)
            return lookup(queries)

        decode("batch", 3, [65], Engine([1, 2]), str.encode, submit)
        self.assertEqual(calls, [["x", "x"], ["x"]])

    def test_child_inherits_budget_and_cannot_rebranch(self):
        class AlwaysSearching(Engine):
            def step(self):
                key = next(iter(self.live))
                path = self.live.pop(key)
                if path.depth == 0:
                    return [(key, "invalid response", [99])]
                return [(key, "<search>x</search>", [98])]

        for mode in ("stream", "batch"):
            e = AlwaysSearching([])
            r = decode(mode, 1, [65], e, str.encode, lookup, order=lambda *_: [1])
            self.assertEqual(r["invalid_actions"], 2)
            self.assertEqual(r["answers"], [None] * 6)
            self.assertEqual(r["searches"], 12)
            self.assertEqual(r["generated_tokens"], 2 + 6 * 3)
            self.assertEqual(r["eligible"], [4, 4])
            self.assertEqual(r["fork_depths"], [1] * 4)
            self.assertIn(b"invalid", bytes(e.starts[1, 2, 1][0]))
