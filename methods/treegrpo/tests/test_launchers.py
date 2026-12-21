"""Compose the native Hydra config without running Ray, a retriever or a model."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def dry_config(self, script, first_arg, **overrides):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "PATH": os.environ["PATH"],
                "MCTS_ENV_FILE": os.devnull,
                "DRY_RUN": "1",
                "DATA_DIR": f"{tmp}/data",
                "OUTPUT_ROOT": tmp,
                **overrides,
            }
            output = subprocess.check_output([ROOT / script, first_arg, "demo"], cwd=tmp, env=env, text=True)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            argv = shlex.split(output.splitlines()[-1])
            end = 3 if argv[1] == "-m" else 2
            with initialize_config_dir(version_base=None, config_dir=str(ROOT / "verl/trainer/config")):
                cfg = compose(config_name="ppo_trainer", overrides=argv[end:])
                OmegaConf.resolve(cfg)
            self.assertEqual(cfg.data.val_files, f"{tmp}/data/test.parquet")
            return argv[:end], cfg

    def test_tree(self):
        cmd, cfg = self.dry_config("training/train-3b.sh", "tree")
        self.assertEqual(cmd, ["python", "-m", "verl.trainer.main_ppo_format_ts"])
        rollout = cfg.actor_rollout_ref.rollout
        self.assertTrue(rollout.tree_search)
        self.assertEqual((rollout.ts_m, rollout.ts_n, rollout.ts_l, rollout.ts_k), (2, 2, 1, 3))
        self.assertEqual(cfg.algorithm.adv_estimator, "tree")
        self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
        self.assertEqual(cfg.trainer.logger, ["console"])

    def test_grpo(self):
        cmd, cfg = self.dry_config("training/train-3b.sh", "chain", GPUS_PER_NODE="4", WANDB_PROJECT="test")
        self.assertEqual(cmd, ["python", "-m", "verl.trainer.main_ppo_format"])
        self.assertFalse(cfg.actor_rollout_ref.rollout.tree_search)
        self.assertEqual(cfg.actor_rollout_ref.rollout.n_agent, 4)
        self.assertEqual(cfg.algorithm.adv_estimator, "grpo")
        self.assertEqual(cfg.data.train_batch_size, 256)
        self.assertEqual(cfg.trainer.logger, ["console", "wandb"])

    def test_eval(self):
        url = "http://localhost:9000/retrieve"
        cmd, cfg = self.dry_config("inference/eval-3b.sh", "/models/merged", RETRIEVER_URL=url)
        self.assertEqual(cmd, ["python", "inference/validate.py"])
        self.assertEqual(cfg.actor_rollout_ref.model.path, "/models/merged")
        self.assertEqual(cfg.actor_rollout_ref.rollout.temperature, 0)
        self.assertEqual(cfg.retriever.url, url)


if __name__ == "__main__":
    unittest.main()
