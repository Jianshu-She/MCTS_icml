import unittest
from types import SimpleNamespace

import numpy as np
from backends import AgentEngine, top_three


class BackendTest(unittest.TestCase):
    def test_missing_native_callback_does_not_spin(self):
        engine = AgentEngine.__new__(AgentEngine)
        engine.live = {"0": (1, 0)}
        engine.steps = 0
        engine.shared = SimpleNamespace(pending=[])
        engine.engine = SimpleNamespace(step=list, has_unfinished_requests=lambda: False)
        with self.assertRaisesRegex(RuntimeError, "queue drained"):
            list(engine.step())

    def test_global_passages(self):
        class Index:
            def __init__(self, scores):
                self.scores = np.array(scores, dtype=np.float32)

            def search(self, embeddings, k):
                return self.scores, np.tile(np.arange(k), (len(embeddings), 1))

        first = Index([[10, 6, 3], [3, 2, 1]])
        second = Index([[9, 8, 2], [6, 5, 4]])
        result = top_three([(0, first), (3, second)], np.ones((2, 4)))
        np.testing.assert_array_equal(result, [[0, 3, 4], [3, 4, 5]])

    def test_completions_keep_ids(self):
        engine = AgentEngine.__new__(AgentEngine)
        engine.steps, engine.shared = 0, None
        engine.live = {"0": (1, 2)}
        sample = SimpleNamespace(text="<answer>Paris</answer>", token_ids=[2, 4], finish_reason="stop")
        result = SimpleNamespace(request_id="0", finished=True, outputs=[sample])
        engine.engine = SimpleNamespace(step=lambda: [result])
        self.assertEqual(list(engine.step()), [((1, 2), sample.text, [2, 4])])
        self.assertEqual(engine.live, {})
