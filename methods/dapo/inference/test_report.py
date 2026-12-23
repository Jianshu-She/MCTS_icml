"""CPU checks for DAPO checkpoint validation and W&B publication."""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from report import check_checkpoint, main, weight_metadata
from safetensors.numpy import save_file


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.model = self.out / "ckpt/global_step_20/actor/huggingface"
        self.model.mkdir(parents=True)
        self.state = self.model.parents[1] / "data.pt"
        self.state.write_bytes(b"state")
        self.index = self.model / "model.safetensors.index.json"

    def shards(self):
        a = self.model / "model-00001-of-00002.safetensors"
        b = self.model / "model-00002-of-00002.safetensors"
        save_file({"a": np.ones(1), "c": np.zeros(1)}, str(a))
        save_file({"b": np.ones(2)}, str(b))
        self.index.write_text(json.dumps({"weight_map": {"b": b.name, "a": a.name, "c": a.name}}))
        return a, b

    def test_single_file_checksum_is_unchanged(self):
        path = self.model / "model.safetensors"
        save_file({"a": np.ones(1)}, str(path))
        check_checkpoint(self.out, 20)
        self.assertEqual(
            weight_metadata(self.model)["model_safetensors_sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
        )

    def test_each_shard_is_hashed_once_in_filename_order(self):
        a, b = self.shards()
        check_checkpoint(self.out, 20)
        info = weight_metadata(self.model)
        self.assertEqual(info["model_safetensors_files"], [a.name, b.name])
        self.assertEqual(info["model_safetensors_sha256"], hashlib.sha256(a.read_bytes() + b.read_bytes()).hexdigest())

    def test_missing_shard(self):
        _, b = self.shards()
        b.unlink()
        with self.assertRaisesRegex(ValueError, b.name):
            check_checkpoint(self.out, 20)

    def test_mismatched_tensor_names(self):
        a, _ = self.shards()
        save_file({"wrong": np.zeros(1)}, str(a))
        with self.assertRaisesRegex(ValueError, "Tensor names"):
            check_checkpoint(self.out, 20)

    def test_missing_state(self):
        self.shards()
        self.state.unlink()
        with self.assertRaisesRegex(ValueError, "data.pt"):
            check_checkpoint(self.out, 20)

    @patch.dict(os.environ, SLURM_JOB_ID="101", WANDB_ENTITY="offline", WANDB_PROJECT="test")
    @patch("report.wandb")
    @patch("report.results")
    def test_verify_published_artifact_from_another_allocation(self, results, wandb):
        self.shards()
        src = self.out / "provenance"
        src.mkdir()
        for name in ("training_job", "training_run", "training_group", "minimal_math500.jsonl"):
            (src / name).write_text("test")
        (self.out / "gpus.json").write_text("[]")
        folder = self.out / "eval/dapo/step_020"
        for mode in (".", "tree16", "iid16"):
            dest = folder / mode
            dest.mkdir(parents=True)
            (dest / "predictions.jsonl").touch()
            (dest / "summary.json").write_text(json.dumps({"model": str(self.model), "tree_parameters": {}}))
            if mode != ".":
                (dest / "config.json").write_text('{"eval_gpu": "test"}')
        metrics = {"checkpoint_step": 20}
        for key in ("greedy_accuracy", "tree30_accuracy", "iid16_accuracy", "tree16_accuracy", "tree16_mean_at_16"):
            metrics[f"math500/{key}"] = 0.5
        results.return_value = metrics, None
        run = wandb.init.return_value.__enter__.return_value
        run.path, run.url = "test/run", "test-url"
        saved = run.log_artifact.return_value.wait.return_value
        saved.qualified_name, saved.digest = "artifact", "digest"
        api = wandb.Api.return_value
        api.run.return_value.configure_mock(group="test", job_type="inference", summary=metrics)
        api.artifact.return_value = saved

        saved.download.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            main(self.out, 20)
        self.assertTrue((folder / "published.json").exists())
        snapshot = shutil.copytree(folder, self.out / "download")
        saved.download.side_effect = None
        saved.download.return_value = snapshot
        os.environ["SLURM_JOB_ID"] = "102"
        main(self.out, 20)
        self.assertTrue((folder / "verified.json").exists())
        self.assertEqual(json.loads((folder / "training_info.json").read_text())["eval_allocation"], "101")
        wandb.init.assert_called_once()

        (src / "minimal_math500.jsonl").write_text("changed")
        with self.assertRaisesRegex(ValueError, "metadata"):
            main(self.out, 20)
