"""Exercise the common launcher with local stand-ins. No model, cluster or account required."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MethodEnvTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name)
        self.settings = self.temp / "settings"
        self.settings.write_text(f"OUTPUT_ROOT={self.temp}/from file\nWANDB_PROJECT=example\n")
        self.hf = self.temp / "hf"
        self.hf.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$HF_CLI.args"\n')
        self.hf.chmod(0o755)

    def launch(self, command, *, method="treepo", **env):
        return subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                'source "$ROOT/../../scripts/method-env.sh"\nmethod_init "$method" run-1\n' + command,
            ],
            check=False,
            cwd=self.temp,
            env={
                "PATH": os.defpath,
                "ROOT": str(ROOT / "methods" / method),
                "method": method,
                "MCTS_ENV_FILE": str(self.settings),
                "HF_CLI": str(self.hf),
                **env,
            },
            text=True,
            capture_output=True,
        )

    def test_settings_and_isolation(self):
        for method in ("treepo", "treegrpo"):
            result = self.launch('echo "$PWD|$PYTHONPATH|$RUN_DIR|$WANDB_RUN_ID"', method=method)
            self.assertEqual(result.returncode, 0, result.stderr)
            folder = ROOT / "methods" / method
            self.assertTrue(
                result.stdout.startswith(f"{folder}|{folder}|{self.temp}/from file/{method}/run-1|{method}-")
            )

    def test_dry_run_has_no_side_effects(self):
        result = self.launch('method_run eval false "two words"', DRY_RUN="1", HF_BUCKET="hf://buckets/org/name")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(r"false two\ words", result.stdout)
        self.assertFalse((self.temp / "from file").exists())
        self.assertFalse(self.hf.with_suffix(".args").exists())

    def test_failure_is_logged_and_never_synced(self):
        result = self.launch("method_run eval bash -c 'echo error >&2; exit 13'", HF_BUCKET="hf://buckets/org/name")
        self.assertEqual(result.returncode, 13, result.stderr)
        self.assertEqual((self.temp / "from file/treepo/run-1/eval.log").read_text(), "error\n")
        self.assertFalse(self.hf.with_suffix(".args").exists())

    def test_shell_override_and_bucket_path(self):
        result = self.launch("method_run eval echo ok", OUTPUT_ROOT=str(self.temp), HF_BUCKET="hf://buckets/org/name/")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.hf.with_suffix(".args").read_text().splitlines(),
            ["sync", str(self.temp / "treepo/run-1"), "hf://buckets/org/name/treepo/run-1", "--format", "quiet"],
        )


if __name__ == "__main__":
    unittest.main()
