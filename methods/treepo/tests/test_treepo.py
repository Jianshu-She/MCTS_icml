"""CPU checks for command construction and grading. No models, jobs or services."""

import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from inference.prepare_math import prepare
from inference.score import score, score_row
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def config(script, *args):
    training = script.startswith("training/")
    directory = "recipe/dapo/config" if training else "verl/trainer/config"
    name = "dapo_trainer" if training else "generation"
    env = {"PATH": os.environ["PATH"], "DRY_RUN": "1", "MCTS_ENV_FILE": "/dev/null"}
    command = subprocess.check_output([ROOT / script, *args], cwd=ROOT, env=env, text=True)
    argv = shlex.split(command.splitlines()[1])
    with initialize_config_dir(config_dir=str(ROOT / directory), version_base=None):
        cfg = compose(config_name=name, overrides=argv[3:])
        OmegaConf.resolve(cfg)
        return cfg


class Launchers(unittest.TestCase):
    def test_paper_comparison(self):
        iid, tree = (
            config("inference/eval-7b.sh", "/model", "test.parquet", "paper-" + proc, "test")
            for proc in ("iid16", "tree16")
        )
        self.assertEqual(iid.data.n_samples, 16)
        self.assertEqual(iid.data.n_samples, tree.data.n_samples)
        self.assertEqual(iid.trainer.n_gpus_per_node, 2)
        self.assertEqual(iid.rollout.tensor_model_parallel_size, 2)
        self.assertEqual(iid.rollout.temperature, 0.6)
        self.assertEqual(iid.rollout.response_length, 16384)
        self.assertEqual(iid.rollout.prompt_length, 2048)
        self.assertNotIn("infer_mode", iid.rollout)
        for key, value in iid.rollout.items():
            self.assertEqual(tree.rollout[key], value, key)
        self.assertEqual(tree.rollout.infer_mode, "tree")
        self.assertEqual(tree.rollout.tree_max_width, 16)
        self.assertEqual(tree.rollout.tree_fixed_step_div, 8)
        self.assertEqual(tree.rollout.tree_max_token_per_step, 2048)
        self.assertEqual(tree.rollout.tree_max_depth, 8)

    def test_pair(self):
        tree, dapo = (config("training/train-7b.sh", arm, "45") for arm in ("tree", "dapo"))
        self.assertEqual(tree.data, dapo.data)
        self.assertEqual(tree.data.seed, 45)
        self.assertEqual(tree.actor_rollout_ref.rollout.tree_max_width, 16)
        self.assertNotIn("infer_mode", dapo.actor_rollout_ref.rollout)
        self.assertEqual(dapo.algorithm.adv_estimator, "grpo")
        for cfg in (tree, dapo):
            self.assertEqual(cfg.actor_rollout_ref.rollout.n, 16)
            self.assertEqual(cfg.actor_rollout_ref.rollout.engine_seed, 45)
            self.assertNotIn("seed", cfg.actor_rollout_ref.rollout)
            self.assertTrue(cfg.algorithm.filter_groups.enable)
            self.assertTrue(cfg.reward_model.overlong_buffer.enable)
            self.assertEqual(cfg.reward_model.overlong_buffer.len, 512)
            self.assertEqual(cfg.reward_model.overlong_buffer.penalty_factor, 1.0)
            self.assertEqual(cfg.trainer.logger, ["console"])

    def test_decoders(self):
        for proc in ("greedy", "iid6", "tree6", "iid16", "tree16"):
            cfg = config("inference/eval-7b.sh", "/model", "test.parquet", proc, "test")
            k = int(proc[4:]) if proc.startswith("tree") else int(proc[3:]) if proc.startswith("iid") else 1
            self.assertEqual(cfg.rollout.n, 1)
            self.assertEqual(cfg.data.n_samples, k)
            self.assertEqual(cfg.rollout.temperature, {1: 0, 6: 0.7, 16: 1.0}[k])
            if proc.startswith("tree"):
                self.assertEqual(cfg.rollout.tree_max_width, k)
                self.assertEqual(cfg.rollout.infer_mode, "tree")
            else:
                self.assertNotIn("infer_mode", cfg.rollout)


class Scoring(unittest.TestCase):
    def test_math500_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "math.parquet"
            source = ROOT / "datasets/eval/minimal_math500.jsonl"
            prepare(source, path)
            table = pd.read_parquet(path)
            self.assertEqual(len(table), 500)
            for row, line in zip(table.itertuples(), source.read_text().splitlines(), strict=True):
                item = json.loads(line)
                self.assertEqual(row.uuid, item["unique_id"])
                self.assertEqual(row.prompt[-1], {"role": "user", "content": item["Question"]})
                self.assertEqual(row.reward_model["ground_truth"], item["Answer"])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            score_row("MATH", ["1"], "1", 6)

    def test_score_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.parquet"
            row = {
                "data_source": "MATH",
                "reward_model": {"ground_truth": "4"},
                "responses": [r"\boxed{4}"] * 6,
            }
            pd.DataFrame([row]).to_parquet(path)
            self.assertEqual(score(path, 6)["MATH"], {"questions": 1, "mean@6": 1, "maj@6": 1})
            self.assertEqual(json.loads(path.with_name("scores.jsonl").read_text())["source"], "MATH")
