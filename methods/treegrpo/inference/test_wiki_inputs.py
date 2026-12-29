import io
import struct
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from wiki_inputs import unpack, vector_blocks


class WikiTest(unittest.TestCase):
    def test_split_inside_float(self):
        matrix = np.arange(15, dtype="<f4").reshape(5, 3)
        data = struct.pack("<4siqqq?iQ", b"IxFI", 3, 5, 0, 0, True, 0, 15) + matrix.tobytes()
        with TemporaryDirectory() as folder:
            a, b = [Path(folder) / name for name in ("a", "b")]
            a.write_bytes(data[:50])
            b.write_bytes(data[50:])
            chunks = list(vector_blocks([a, b], 5, 3, 2))
            self.assertEqual([offset for offset, _ in chunks], [0, 2, 4])
            np.testing.assert_array_equal(np.concatenate([v for _, v in chunks]), matrix)
            b.write_bytes(data[50:-1])
            with self.assertRaisesRegex(ValueError, "Short"):
                list(vector_blocks([a, b], 5, 3, 2))

    def test_offsets(self):
        data = b'{"id":"0"}\n{"id":"1","contents":"doc"}\n'
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with tarfile.open(folder / "wiki-18.jsonl.gz", "w:gz") as t:
                info = tarfile.TarInfo("inner/wiki_dump.jsonl")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
            unpack(folder, 2, len(data))
            offsets = np.fromfile(folder / "offsets.u64", dtype=np.uint64)
            self.assertEqual(
                (folder / "passages.jsonl").read_bytes()[offsets[1] : offsets[2]], data.splitlines(True)[1]
            )
            with self.assertRaisesRegex(ValueError, "different sizes"):
                unpack(folder, 1, len(data))
