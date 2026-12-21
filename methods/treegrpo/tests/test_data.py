"""Check the Search-R1 input format and split selection without downloading FlashRAG."""

import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

import datasets


def prepare(directory, stage, splits):
    source = {
        split: datasets.Dataset.from_dict({"question": [f"Question for {split}"], "golden_answers": [[split]]})
        for split in splits
    }
    argv = ["prepare", "--dataset", "fixture", "--data_sources", "hotpotqa", "--local_dir", directory]
    with patch.object(sys, "argv", argv), patch.object(datasets, "load_dataset", return_value=source) as load:
        runpy.run_module(f"scripts.data_process.qa_search_{stage}_merge", run_name="__main__")
        load.assert_called_once_with("fixture", "hotpotqa")


class HotpotDataTests(unittest.TestCase):
    def test_splits_and_ground_truth(self):
        for stage, splits, expected in [
            ("train", ["train", "dev"], "train"),
            ("test", ["train", "dev"], "dev"),
            ("test", ["train", "dev", "test"], "test"),
        ]:
            with self.subTest(stage=stage, splits=splits), tempfile.TemporaryDirectory() as tmp:
                prepare(tmp, stage, splits)
                (row,) = pq.read_table(Path(tmp) / f"{stage}.parquet").to_pylist()
                self.assertEqual(row["data_source"], "hotpotqa")
                self.assertEqual(row["reward_model"]["ground_truth"]["target"], [expected])
                self.assertIn(f"Question for {expected}?", row["prompt"][0]["content"])

    def test_validation_never_uses_training_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "no test or dev split"):
                prepare(tmp, "test", ["train"])
            self.assertFalse((Path(tmp) / "test.parquet").exists())
