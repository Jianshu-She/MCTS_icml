"""CPU tests of request grouping and synchronized stage accounting."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from profile_batch import measure
from test_latency import completion


class ProfileTest(unittest.TestCase):
    @patch("profile_batch.torch.cuda.synchronize")
    def test_batches(self, sync):
        calls = []

        class Model:
            def generate(
                self,
                prompts=None,
                sampling_params=None,
                use_tqdm=False,
                prompt_token_ids=None,
            ):
                ids = prompt_token_ids or [p["prompt_token_ids"] for p in prompts]
                width = getattr(sampling_params, "n", 1)
                calls.append((len(ids), width))
                return [
                    NS(
                        prompt_token_ids=p,
                        outputs=[
                            completion([1, 2], [-0.1, -0.2]) for _ in range(width)
                        ],
                    )
                    for p in ids
                ]

        tok = NS(
            eos_token_id=3,
            decode=lambda ids, **kw: "1",
            apply_chat_template=lambda *a, **kw: [10],
        )
        rows = [{"Question": "test", "Answer": "1", "unique_id": i} for i in range(8)]
        for method, expected in [("tree6", [(16, 1), (32, 1)]), ("iid6", [(8, 6)])]:
            calls.clear()
            result = measure(
                Model(),
                tok,
                rows,
                method,
                {"temperature": 1.2, "top_p": 0.95, "allowed_token_ids": None},
            )
            self.assertEqual(expected, calls)
            self.assertAlmostEqual(sum(result["stages"].values()), result["seconds"])
            self.assertEqual(
                [v["question_id"] for v in result["predictions"]], list(range(8))
            )
            if method == "tree6":
                self.assertEqual(result["predictions"][0]["root_tokens"], 4)
                self.assertIn("fork_selection", result["stages"])


if __name__ == "__main__":
    unittest.main()
