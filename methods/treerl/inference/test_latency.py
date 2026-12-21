"""CPU-only deterministic tests using scripted completions."""

import unittest
from types import SimpleNamespace as NS

from latency import dynamic, online_tree, run
from latency_report import summarize


def completion(ids, scores, text=""):
    return NS(
        token_ids=ids,
        text=text,
        finish_reason="stop",
        logprobs=[{i: NS(logprob=s)} for i, s in zip(ids, scores)],
    )


class Engine:
    def __init__(self, scripts):
        self.scripts = iter(scripts)
        self.jobs = {}
        self.prompts = []

    def add_request(self, key, prompt, params):
        self.prompts.append(prompt["prompt_token_ids"])
        self.jobs[key] = iter(next(self.scripts))

    def abort_request(self, key):
        del self.jobs[key]

    def step(self):
        result = []
        for key, script in list(self.jobs.items()):
            token, score, text, end = next(script)
            if end:
                del self.jobs[key]
            result.append(
                NS(
                    request_id=key,
                    outputs=[completion([token], [score], text)],
                    finished=end,
                )
            )
        return result


class LatencyTests(unittest.TestCase):
    def online(self, scripts):
        engine = Engine(scripts)
        caps = []

        def parameters(cap, **kwargs):
            caps.append(cap)

        vocab = {1: "1", 2: "2", 3: "Answer", 4: "Conclusion"}
        tok = NS(decode=lambda ids, **kw: vocab[ids[0]])
        result = online_tree(engine, tok, [10], parameters, 4, 2.3)
        self.assertFalse(engine.jobs)
        self.assertEqual(result["generated_sequences"], len(scripts))
        self.assertEqual(result["generated_tokens"], sum(map(len, scripts)))
        return result, engine.prompts, caps

    def test_no_fallback(self):
        result, _, _ = self.online(
            [
                [(1, -2.3, "", False), (2, -4, "", True)],
                [(3, -0.1, "", False), (2, -4, "", False), (1, -0.1, "", True)],
            ]
        )
        self.assertEqual(result["split_offsets"], [None, None])
        self.assertEqual(result["forks"], 0)

    def test_one_online_fork_keeps_root(self):
        result, prompts, caps = self.online(
            [
                [(1, -0.1, "", False), (2, -3, "", False), (1, -5, "", False), (1, -1, "", True)],
                [(1, -1, "", True)],
                [(1, -4, "", False), (1, -1, "", True)],
                [(2, -1, "", True)],
            ]
        )
        self.assertEqual(prompts, [[10], [10], [10, 1], [10, 1]])
        self.assertEqual(caps, [4, 4, 3, 3])
        self.assertEqual(result["split_offsets"], [1, None])
        self.assertEqual(result["candidate_answers"], ["1211", "111", "12", "1"])
        self.assertEqual(result["engine_steps"], 4)
        self.assertEqual(result["path_cap_hits"], 1)

    def test_two_online_forks(self):
        result, prompts, _ = self.online(
            [
                [(1, -3, "", False), (2, -1, "", True)],
                [(1, -1, "", False), (4, -3, "", False), (1, -1, "", True)],
                *[[(2, -1, "", True)] for _ in range(4)],
            ]
        )
        self.assertEqual(result["split_offsets"], [0, 1])
        self.assertEqual(result["forks"], 2)
        self.assertEqual(prompts, [[10]] * 4 + [[10, 1]] * 2)
        self.assertEqual(result["engine_steps"], 3)

    def test_interleaved_fork(self):
        engine = Engine(
            [
                [(1, -0.1, "a", False), (2, -4, "b", False), (3, -0.1, "\n\n", False)],
                [(4, -0.1, "c", False), (5, -0.1, "d", True)],
                [(6, -0.2, "\n", False), (7, -0.2, "\n", False)],
                [(8, -0.3, "e", True)],
                [(9, -0.1, "f", True)],
            ]
        )
        paths, tokens, forks = dynamic(engine, [10], lambda *a, **k: None, 2, 4, 2.0, 2)
        self.assertEqual([p.ids for p in paths], [[1, 6, 7, 9], [4, 5]])
        self.assertEqual(engine.prompts, [[10], [10], [10, 1], [10, 1], [10, 1, 6, 7]])
        self.assertEqual((tokens, forks), (9, 1))
        self.assertFalse(engine.jobs)

    def test_eos_wins(self):
        engine = Engine([[(1, -3, "x", False), (2, -0.1, "y", True)], [(3, -0.1, "", True)]])
        paths, tokens, forks = dynamic(engine, [10], lambda *a, **k: None, 1, 2, 2.0, 1)
        self.assertEqual((paths[0].ids, tokens, forks), ([3], 3, 1))

    def test_all_procedures(self):
        sampled_min_p = []
        masks = []

        class Fake:
            def generate(self, prompt_token_ids, sampling_params, use_tqdm):
                params = sampling_params
                if not isinstance(params, list):
                    params = [params] * len(prompt_token_ids)
                masks.extend(sp.allowed_token_ids for sp in params)
                sampled_min_p.extend(sp.min_p for sp in params)
                return [
                    NS(
                        prompt_token_ids=p,
                        outputs=[completion([1, 2], [-0.1, -0.2]) for _ in range(sp.n)],
                    )
                    for p, sp in zip(prompt_token_ids, params)
                ]

        llm = Fake()
        tok = NS(eos_token_id=3, decode=lambda ids, **kwargs: "1")
        args = NS(
            allowed_token_ids=[0, 1, 2, 3],
            cap=8,
            temperature=1.2,
            top_p=0.95,
            min_p=0.05,
            tree6=(2, 1, 2),
            alternatives=2,
        )
        for proc, width, tokens in [
            ("tree30", 30, 60),
            ("tree6", 6, 12),
            ("iid6", 6, 12),
            ("greedy", 1, 2),
            ("dynamic1", 1, 1),
            ("dynamic6", 6, 6),
        ]:
            llm.llm_engine = Engine([[(1, -0.1, "x", True)]] * width)
            sampled_min_p.clear()
            masks.clear()
            result = run(llm, tok, [10], proc, args, 2.0)
            if proc.startswith("tree"):
                self.assertEqual(masks, [args.allowed_token_ids] * width)
            if proc == "tree6":
                self.assertEqual(sampled_min_p, [0.05] * 6)
            self.assertEqual(result["generated_sequences"], width)
            self.assertEqual(result["generated_tokens"], tokens)
        self.assertEqual(run(llm, tok, [10], "calibrate", args, None), [0.2, 0.1])

    def test_deadlines(self):
        rows = [
            {
                "question_id": i,
                "latency_s": i + 1,
                "correct": i != 1,
                "generated_tokens": 4,
            }
            for i in range(3)
        ]
        self.assertEqual(summarize(rows, [1, 3]), [3, 66.67, 2, 4, 33.33, 66.67])


if __name__ == "__main__":
    unittest.main()
