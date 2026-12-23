import json
import tempfile
import unittest
from pathlib import Path

from calibrate_threshold import calibrate, evaluate, fit, parse_root


def tree(scores, sites, masked=()):
    return {
        "root_logprobs": [-s for s in scores],
        "root_mask": [i in masked for i in range(len(scores))],
        "nodes": [{"length": len(scores)}] + [{"parent": 0, "split": i} for i in sites * 2],
    }


class CalibrationTests(unittest.TestCase):
    def test_strict_crossing_mask_and_ties(self):
        root = parse_root(tree([9, 2, 4, 4, 0], [3, 2], masked=[0]))
        self.assertEqual(fit([root]), 2)
        self.assertEqual(root.first_crossing(2), 2)
        self.assertIsNone(root.first_crossing(4))
        self.assertEqual(evaluate([root], 2)["matches"], 1)

    def test_terminal_maximum_and_no_trigger_count_as_misses(self):
        terminal = parse_root(tree([2, 5], [0, 1]))
        masked = parse_root(tree([9], [], masked=[0]))
        result = evaluate([terminal, masked], 0)
        self.assertEqual(result["matches"], 0)
        self.assertEqual(result["top2_rate"], 0.5)
        self.assertEqual(result["expected_paths"], 4)

    def test_intervals_touch_without_overlapping(self):
        roots = [parse_root(tree([a, b, 0], [0, 1])) for a, b in [(1, 3), (3, 5), (2, 4)]]
        self.assertEqual(fit(roots), 2)
        self.assertEqual(evaluate(roots, 2)["matches"], 2)

    def test_inconsistent_saved_split(self):
        with self.assertRaisesRegex(ValueError, "Saved branches"):
            parse_root(tree([1, 4, 0], [0, 2]))

    def test_forward_rules_use_earlier_steps_across_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for step, score in [(0, 1), (1, 3), (2, 3)]:
                row = {"policy_step": step, "prompt_id": str(step), "temperature": 1.2, "top_p": 0.95, "cap": 10}
                row["trees"] = [tree([score, score + 1, 0], [0, 1])] * (step + 1)
                with (Path(tmp) / f"rank-{1 - step % 2}.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
            result = calibrate(Path(tmp), window=1)
        self.assertEqual([w["last_update"] for w in result["windows"]], [1, 2, 3])
        forward = result["forward"]
        self.assertEqual(forward["frozen"]["matches"], 0)
        self.assertEqual(forward["rolling"]["match_rate"], 3 / 5)
        self.assertEqual(forward["expanding"]["match_rate"], 3 / 5)
