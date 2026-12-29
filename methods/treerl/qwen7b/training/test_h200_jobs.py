"""Offline Slurm submission and checkpoint tests. No cluster or real weights needed."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h200
import numpy as np
from safetensors.numpy import save_file

TRAINING = Path(__file__).resolve().parent
REPO = TRAINING.parents[3]
COMMIT = "abcd1234" * 5


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "methods").symlink_to(REPO / "methods")
        (self.repo / "scripts").symlink_to(REPO / "scripts")
        (self.repo / ".env").write_text(f"OUTPUT_ROOT={self.root}/out\nWANDB_PROJECT=test\n")
        self.calls = self.repo / "submissions"
        (self.root / "python3").symlink_to(sys.executable)
        self.mock_command("git", f"if [[ $1 == rev-parse ]]; then echo {COMMIT}; fi")
        self.mock_command("squeue", "exit 0")
        self.mock_command(
            "sbatch",
            'if [[ -f submissions ]]; then echo 102; else echo "101;test"; fi\necho "$*" >> submissions',
        )

    def mock_command(self, name, script):
        exe = self.root / name
        exe.write_text("#!/bin/bash\n" + script + "\n")
        exe.chmod(0o755)

    def launch(self, *args, ok=True):
        result = subprocess.run(
            ["/bin/bash", TRAINING / "submit-h200.sh", *args],
            check=False,
            cwd=self.repo,
            env={"PATH": f"{self.root}:/usr/bin:/bin", "OUTPUT_ROOT": "/stale"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result.stdout

    def test_single_pilot(self):
        args = ("q14", "pilot", "100", "45", "40")
        self.launch("q14", "pair", "100", "45", "40", ok=False)
        self.launch("q14", "full", ok=False)
        self.launch("r1", "pilot", "100", "45", "nan", "--submit", ok=False)
        self.launch(*args, "--typo", ok=False)
        self.assertIn("Preview only", self.launch(*args))
        self.assertFalse(self.calls.exists())
        self.assertIn("tree14b-q14-8k-100-seed45-pilot-101", self.launch(*args, "--submit"))
        (pilot,) = self.calls.read_text().splitlines()
        self.assertIn("--time=73 --mem=512G --no-requeue", pilot)
        self.assertTrue(pilot.endswith(f"q14 pilot 100 45 {COMMIT} 40 73"))

    def test_q14_shared_limit(self):
        self.launch("q14", "pair", "100", "45")
        (pair,) = self.calls.read_text().splitlines()
        self.assertIn("--time=08:00:00 --mem=512G --no-requeue", pair)
        self.assertTrue(pair.endswith(f"h200.sbatch q14 pair 100 45 {COMMIT}"))
        path = self.root / "out/treerl/tree14b-q14-8k-340-seed45-smoke-101"
        path.mkdir(parents=True)
        (path / "smoke-eval.json").write_text("{}")
        (path / "success").write_text(COMMIT)
        self.launch("q14", "full", "100", "45", "101", ok=False)
        self.launch("q14", "full", "340", "45", "101")
        _, full = self.calls.read_text().splitlines()
        self.assertIn("--time=08:00:00 --mem=512G --no-requeue", full)
        self.assertTrue(full.endswith(f"q14 full 340 45 {COMMIT} 101"))

    def test_q14_deferred_eval(self):
        args = ("q14", "eval", "100", "45", "101")
        out = self.root / "out/treerl/tree14b-q14-8k-100-seed45-full-101"
        for step in range(20, 101, 20):
            folder = out / f"ckpt/_actor_global_step{step}"
            folder.mkdir(parents=True)
            (folder / "checkpoint_complete.json").write_text("{}")
        self.launch(*args, ok=False)
        self.assertFalse(self.calls.exists())
        (out / "success").write_text(COMMIT)
        self.launch(*args)
        smoke, full = self.calls.read_text().splitlines()
        self.assertIn("eval/h200.sbatch q14 100 45 101", smoke)
        self.assertIn("--array=20-100:20%1", full)
        self.assertIn("--dependency=afterok:101", full)

    def test_q14_smoke_gates_training_inside_job(self):
        # Replace only the inner Bash invocations, so the real batch script drives the phases.
        self.mock_command("bash", 'echo "$*" >> phases\nif [[ $3 == smoke ]]; then exit "$SMOKE_EXIT"; fi')
        for code in (35, 0):
            job = subprocess.run(
                ["/bin/bash", TRAINING / "h200.sbatch", "q14", "pair", "100", "45", COMMIT],
                env={
                    "PATH": f"{self.root}:/usr/bin:/bin",
                    "SLURM_SUBMIT_DIR": str(self.repo),
                    "SLURM_JOB_ID": "101",
                    "SMOKE_EXIT": str(code),
                },
                check=False,
            )
            self.assertEqual(job.returncode, code)
            phases = self.repo / "phases"
            calls = phases.read_text().splitlines()
            self.assertEqual(len(calls), 1 if code else 2)
            self.assertTrue(calls[0].endswith(f"q14 smoke 100 45 {COMMIT}"))
            if not code:
                self.assertTrue(calls[1].endswith(f"q14 full 100 45 {COMMIT} 101"))
            phases.unlink()

    def test_dependency(self):
        self.assertEqual(self.launch("r1", "pair", "100", "45"), "Smoke job 101\nTraining job 102\n")
        smoke, full = self.calls.read_text().splitlines()
        self.assertTrue(smoke.endswith(f"r1 smoke 100 45 {COMMIT}"))
        self.assertTrue(full.endswith(f"r1 full 100 45 {COMMIT} 101"))
        self.assertIn("--dependency=afterok:101 --kill-on-invalid-dep=yes", full)
        self.assertIn("--time=3-00:00:00", full)

    def test_receipt(self):
        self.launch("m7i", "smoke", "340")
        path = self.root / "out/treerl/tree7b-m7i-8k-340-seed45-smoke-101"
        path.mkdir(parents=True)
        (path / "smoke-eval.json").write_text('{"correct": false}')
        (path / "success").write_text("another commit")
        self.launch("m7i", "full", "340", "45", "101", ok=False)
        (path / "success").write_text(COMMIT)
        self.launch("r1", "full", "340", "45", "101", ok=False)
        self.launch("m7i", "full", "100", "45", "101", ok=False)
        self.launch("m7i", "full", "340", "46", "101", ok=False)
        self.launch("m7i", "full", "340", "45", "101")
        smoke, full = self.calls.read_text().splitlines()
        self.assertIn("m7i smoke", smoke)
        self.assertIn("--time=7-00:00:00", full)

    def test_no_submission(self):
        for args in [(), ("other",), ("r1", "pair", "200"), ("r1", "pair", "100", "-1"), ("m7i", "full")]:
            self.launch(*args, ok=False)
        self.mock_command("squeue", "echo 321")
        self.launch("r1", "pair", ok=False)
        self.mock_command("squeue", "exit 0")
        (self.repo / ".env").write_text("WANDB_PROJECT=test\n")
        self.launch("r1", "pair", ok=False)
        self.assertFalse(self.calls.exists())

    def test_no_full_job_after_submission_failure(self):
        self.mock_command("sbatch", 'echo "$*" >> submissions\nexit 1')
        self.launch("r1", "pair", ok=False)
        self.assertEqual(len(self.calls.read_text().splitlines()), 1)

    def test_eval_is_deferred_and_gated(self):
        args = ("r1", "eval", "100", "45", "27001")
        out = self.root / "out/treerl/tree7b-r1-8k-100-seed45-full-27001"
        out.mkdir(parents=True)
        self.launch(*args, ok=False)
        (out / "success").write_text(COMMIT)
        self.launch(*args, ok=False)
        for step in range(20, 101, 20):
            folder = out / f"ckpt/_actor_global_step{step}"
            folder.mkdir(parents=True)
            (folder / "checkpoint_complete.json").write_text("{}")
        self.launch("m7i", *args[1:], ok=False)
        self.launch(*args)
        smoke, full = self.calls.read_text().splitlines()
        self.assertIn("eval/h200.sbatch r1 100 45 27001", smoke)
        self.assertTrue(smoke.endswith(f"{COMMIT} smoke"))
        self.assertIn("--array=20-100:20%1", full)
        self.assertIn("--dependency=afterok:101 --kill-on-invalid-dep=yes", full)
        self.assertTrue(full.endswith(f"{COMMIT} 101"))


class CheckpointTest(unittest.TestCase):
    def test_export_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke"
            ckpt = out / "ckpt/_actor_global_step2"
            ckpt.mkdir(parents=True)
            index = {"metadata": {"total_size": 8}, "weight_map": {}}
            for key in ["a", "b"]:
                filename = f"{key}.safetensors"
                index["weight_map"][key] = filename
                save_file({key: np.ones(1, dtype="float32")}, str(ckpt / filename))
            (ckpt / "model.safetensors.index.json").write_text(json.dumps(index))
            for name in [*h200.TOKENIZER, "generation_config.json"]:
                (ckpt / name).write_text("{}")
            (out / "final").symlink_to(ckpt)
            marker = ckpt / "checkpoint_complete.json"
            marker.write_text('{"status":"complete","global_step":10}')
            with self.assertRaisesRegex(ValueError, "completion marker"):
                h200.verify(out, 2)
            marker.write_text('{"status":"complete","global_step":2}')
            state = out / "ckpt/_actor_ckpt_global_step2/global_step2"
            state.mkdir(parents=True)
            (out / "calibration").mkdir()
            for rank in [0, 1]:
                (state / f"{rank}_optim_states.pt").write_bytes(b"state")
                trace = json.dumps({"cap": 8192, "trees": [{}] * 6}) + "\n"
                (out / f"calibration/rank-{rank}.jsonl").write_text(trace * 16)
            with self.assertRaisesRegex(ValueError, "W&B"):
                h200.verify(out, 2)
            log = out / "wandb/offline-run-test/run-smoke.wandb"
            log.parent.mkdir(parents=True)
            log.write_bytes(b"log")
            with patch.object(h200, "smoke_eval", return_value={"correct": False}) as evaluate:
                h200.verify(out, 2)
                evaluate.assert_called_once_with(ckpt)
            self.assertEqual(json.loads((out / "smoke-eval.json").read_text()), {"correct": False})
            (out / "calibration/rank-1.jsonl").write_text(trace)
            with self.assertRaisesRegex(ValueError, "16 traces"):
                h200.verify(out, 2)
            index["weight_map"]["extra"] = "a.safetensors"
            (ckpt / "model.safetensors.index.json").write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "Shard index mismatch"):
                h200.verify(out, 2)


if __name__ == "__main__":
    unittest.main()
