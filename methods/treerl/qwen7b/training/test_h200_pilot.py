"""CPU checks for the timing patch, budget limit, and staged model path."""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import h200
import pilot

Q = Path(__file__).resolve().parents[1]


class PilotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_limit(self):
        for invalid in ("0", "-1", "", "1e2", "2940.01", "NaN", "inf"):
            with self.assertRaises(ValueError):
                pilot.limit(invalid)
        self.assertEqual(pilot.limit("2940"), (1, Decimal(49)))
        self.assertEqual(pilot.limit("0.5"), (180, Decimal("1.5")))
        minutes, charge = pilot.limit("40.5")
        self.assertEqual(minutes, 72)
        self.assertLessEqual(charge, 49)
        self.assertGreater(charge + Decimal("40.5") / 60, 49)

    def test_projection(self):
        torch = Mock()
        torch.cuda.max_memory_allocated.return_value = 5 * 2**30
        ticks = [0, 10, 20, 21, 26, 31, 32, 38, 46, 51]
        with (
            patch.dict(sys.modules, torch=torch),
            patch.dict(os.environ, PILOT_START="100", PILOT_JOB_RATE="40"),
            patch.object(pilot.time, "time", return_value=105),
            patch.object(pilot.time, "monotonic", side_effect=ticks),
        ):
            clock = pilot.PilotClock(self.root / "final")
            report = self.root / "timing.json"
            for step in (1, 2, 3):
                status = {}
                clock.rollout_done()
                clock.update_done(step, status)
                self.assertEqual(status["pilot_peak_actor_gib"], 5)
                self.assertTrue(clock.path.is_file())
                self.assertFalse(report.exists())
                clock.logged(step, 3)
        data = json.loads(report.read_text())
        self.assertEqual(data["update_seconds_excluding_saves"], [20, 10, 14])
        self.assertEqual(data["warm_seconds_per_update"], 12)
        self.assertEqual(data["checkpoint_and_log_seconds"], 5)
        self.assertAlmostEqual(data["estimated_hours_to_step_100_checkpoint"], 1353 / 3600)
        self.assertAlmostEqual(data["estimated_credits_to_step_100_checkpoint"], 1353 * 40 / 3600)

    def test_private_trainer(self):
        build = self.root / "build"
        subprocess.run(["bash", Q / "setup_code.sh", build], check=True)
        trainer = build / "openrlhf/trainer/reinforce_trainer.py"
        self.assertNotIn("PilotClock", trainer.read_text())
        with (Q / "patches/timing.patch").open() as source:
            subprocess.run(["patch", "-s", "-f", "-F0", "-p1", "-d", build], stdin=source, check=True)
        compile(trainer.read_bytes(), str(trainer), "exec")
        for method in ("rollout_done", "update_done", "logged"):
            self.assertEqual(trainer.read_text().count(f"timer.{method}("), 1)

    def test_staged_qwen_loader(self):
        source = self.root / "model"
        source.mkdir()
        (source / "config.json").write_text('{"max_position_embeddings":32768}')
        torch = Mock()
        torch.cuda.device_count.return_value = 4
        torch.cuda.get_device_name.return_value = "NVIDIA H200 NVL"
        actor = ast.parse((Q.parent / "openrlhf/models/actor.py").read_text())
        loader = next(
            n for n in ast.walk(actor) if isinstance(n, ast.If) and "pretrain_or_model.lower()" in ast.unparse(n.test)
        )
        for profile in ("r1", "q14"):
            out = self.root / profile
            (out / "provenance").mkdir(parents=True)
            with patch.dict(sys.modules, torch=torch), patch.object(h200, "snapshot", return_value=source):
                h200.stage(out, profile)
            view = out / "Qwen-base"
            self.assertTrue((view / "config.json").samefile(source / "config.json"))
            self.assertIn(f"BASE_MODEL=$out/{view.name}", (Q / "training/h200.sbatch").read_text())
            model = Mock()
            env = {
                "self": Mock(),
                "AutoModelForCausalLM": model,
                "pretrain_or_model": str(view),
                "nf4_config": None,
                "attn_implementation": "eager",
            }
            exec(compile(ast.Module([loader], []), "actor", "exec"), env)  # noqa: S102 - local loader branch
            options = model.from_pretrained.call_args.kwargs
            self.assertEqual(options["attn_implementation"], "sdpa")
            self.assertNotIn("empty_init", options)
