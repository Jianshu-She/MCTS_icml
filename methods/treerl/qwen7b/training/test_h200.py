"""CPU contract tests for the private trainer. No imports from Ray or CUDA."""

import argparse
import ast
import os
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

Q = Path(__file__).resolve().parents[1]


class RecipeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.build = cls.root / "private"
        subprocess.run(["bash", Q / "setup_code.sh", cls.build], check=True)
        for src in cls.build.rglob("*.py"):
            compile(src.read_bytes(), str(src), "exec")
        stub = cls.root / "python3"
        stub.write_text('#!/bin/bash\nshift 2\nprintf "%s\\n" "$@"\n')
        stub.chmod(0o755)
        # Execute the real parser and the engine factory with GPU creation stubbed out.
        src = cls.build / "train_reinforce_ray.py"
        cls.main = ast.parse(src.read_text()).body[-1].body
        engine = cls.build / "openrlhf/trainer/ray/vllm_engine.py"
        cls.factory = next(
            f
            for f in ast.parse(engine.read_text()).body
            if isinstance(f, ast.FunctionDef) and f.name == "create_vllm_engines"
        )

    def launch(self, variant, steps=100, smoke=False, pilot=False):
        env = dict(
            os.environ,
            PATH=f"{self.root}:{os.environ['PATH']}",
            BASE_MODEL="/model",
            TREERL_7B_BUILD=str(self.build),
            TREERL_SMOKE=str(int(smoke)),
            TREERL_PILOT=str(int(pilot)),
            H200_UPDATES=str(steps),
            WANDB_PROJECT="test",
            WANDB_GROUP="test",
            SAVE_DS="1",
        )
        output = subprocess.check_output(
            ["bash", Q / "training/train-7b.sh", variant, "tree", "45", self.root / "test"],
            env=env,
            text=True,
        )
        with unittest.mock.patch("sys.argv", ["train", *output.splitlines()]):
            context = {"argparse": argparse, "datetime": datetime, "train": Mock()}
            exec(compile(ast.Module(self.main, []), "train", "exec"), context)  # noqa: S102 - local trainer parser
        return context["args"]

    def test_timing_recipe(self):
        args = self.launch("q14-8k", pilot=True)
        self.assertTrue(args.adam_offload and args.gradient_checkpointing and args.save_ckpt)
        self.assertEqual((args.stop_after_updates, args.save_steps, args.generate_max_len), (3, 3, 8192))
        self.assertEqual((args.zero_stage, args.train_batch_size, args.num_trace_per_sample), (2, 480, 30))
        for variant in ("m7i-8k", "r1-8k", "q14-8k"):
            pilot = vars(self.launch(variant, pilot=True))
            full = vars(self.launch(variant))
            self.assertEqual(pilot["stop_after_updates"], 3)
            self.assertEqual(pilot["save_steps"], 3)
            self.assertEqual({k for k in full if full[k] != pilot[k]}, {"stop_after_updates", "save_steps"})

    def test_q14_training(self):
        for steps in (100, 340):
            full = vars(self.launch("q14-8k", steps))
            smoke = vars(self.launch("q14-8k", steps, smoke=True))
            self.assertEqual({k for k in full if full[k] != smoke[k]}, {"stop_after_updates", "save_steps"})
            self.assertEqual((smoke["stop_after_updates"], smoke["save_steps"]), (2, 2))
            self.assertEqual((full["stop_after_updates"], full["save_steps"]), (steps, 10))
            self.assertEqual((full["init_kl_coef"], full["min_p"], full["generate_max_len"]), (1e-4, 0, 8192))
            self.assertTrue(full["adam_offload"] and full["save_ckpt"] and full["use_wandb"])

    def test_schedule(self):
        for steps, episodes in [(100, 1), (340, 4)]:
            for smoke in (False, True):
                args = self.launch("m7i-8k", steps, smoke)
                self.assertEqual(
                    (args.stop_after_updates, args.save_steps, args.num_episodes),
                    (2 if smoke else steps, 2 if smoke else 10, episodes),
                )
                self.assertEqual((args.prompt_max_len, args.generate_max_len), (1024, 8192))
                self.assertEqual((args.m, args.n, args.l, args.t), (6, 2, 1, 2))
                self.assertEqual(
                    (args.rollout_batch_size, args.num_trace_per_sample, args.train_batch_size), (16, 30, 480)
                )
                self.assertEqual((args.actor_learning_rate, args.min_p, args.invalid_reward), (1.5e-6, 0.05, 0))
                self.assertEqual(
                    (args.actor_num_gpus_per_node, args.ref_num_gpus_per_node, args.vllm_num_engines), (2, 2, 2)
                )
                self.assertTrue(args.colocate_actor_ref and args.save_ckpt and args.branch_trace_dir)
                self.assertTrue(args.use_wandb and args.wandb_id)
                self.assertEqual(args.prompt_data, [f"{Q}/data/math_train_1600.jsonl,1"])

    def test_context_limit(self):
        src = ast.parse((self.build / "train_reinforce_ray.py").read_text())
        call = next(
            n for n in ast.walk(src) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "create_vllm_engines"
        )
        for variant, limit in [("m7i", 4096), ("m7i-8k", 9216), ("q14-8k", 9216)]:
            actor = Mock()
            env = {"args": self.launch(variant), "LLMRayActor": actor}
            exec(compile(ast.Module([self.factory], []), "engine", "exec"), env)  # noqa: S102 - local factory
            eval(compile(ast.Expression(call), "engine", "eval"), env)
            self.assertEqual(actor.options.return_value.remote.call_args.kwargs["max_model_len"], limit)

    def test_paper_profile(self):
        args = self.launch("r1-8k")
        self.assertEqual((args.init_kl_coef, args.min_p, args.invalid_reward), (1e-4, 0, 0))
        self.assertEqual((args.temperature, args.top_p, args.generate_max_len), (1.2, 0.95, 8192))
        self.assertEqual((args.train_batch_size, args.num_trace_per_sample), (480, 30))
        self.assertTrue(args.use_weighted_value and args.use_all_terminals and args.process_supervision)
        self.assertEqual(args.weighted_value_style, "sqrt")
        self.assertEqual(self.launch("m7i-8k").init_kl_coef, 0)
        src = ast.parse((self.build / "openrlhf/trainer/ppo_utils/experience_maker.py").read_text())
        func = next(f for f in src.body if getattr(f, "name", "") == "extract_qa_for_qwen")
        env = {}
        exec(compile(ast.Module([func], []), "extract", "exec"), env)  # noqa: S102 - local transcript parser
        parse = env[func.name]
        self.assertEqual(
            parse("<｜begin▁of▁sentence｜><｜User｜>Q<｜Assistant｜><think>R</think>A<｜end▁of▁sentence｜>"),
            ("Q", "<think>R</think>A"),
        )
        self.assertEqual(parse("<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\nA<|im_end|>"), ("Q", "A"))

    def test_previous_profiles(self):
        for name, updates in [("m7i", 60), ("m7p", 60), ("lr5", 100)]:
            args = self.launch(name)
            self.assertEqual((args.stop_after_updates, args.generate_max_len), (updates, 2048))
            self.assertIsNone(args.use_wandb)


if __name__ == "__main__":
    unittest.main()
