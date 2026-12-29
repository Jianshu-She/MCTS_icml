"""Pin Search-R1, the Wikipedia FlatIP index and corpus, and HotpotQA dev."""

import hashlib
import json
import shutil
import struct
import tarfile
from array import array
from contextlib import ExitStack
from pathlib import Path

MANIFEST = Path(__file__).with_name("inputs.json")
INPUTS = json.loads(MANIFEST.read_bytes())
REVISION = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:16]
PASSAGES = 21_015_324
CORPUS_BYTES = 14_393_573_105


def verify(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Bad size for {path}")
    with path.open("rb") as f:
        # The Hub returns Git blob IDs for small files and SHA-256 for LFS.
        if len(digest) == 40:
            actual = hashlib.sha1(f"blob {size}\0".encode() + f.read(), usedforsecurity=False)
        else:
            actual = hashlib.file_digest(f, "sha256")
    if actual.hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")


def unpack(folder, count=PASSAGES, size=CORPUS_BYTES):
    # Despite the filename this is a gzipped tar. Read only the pinned JSONL
    # member, never extract archive paths. Offsets avoid an extra Arrow cache.
    data = folder / "passages.tmp"
    offsets = array("Q", [0])
    with tarfile.open(folder / "wiki-18.jsonl.gz", "r|gz", bufsize=2**20) as tar:
        member = tar.next()
        if not member or not member.isfile() or not member.name.endswith("/wiki_dump.jsonl") or member.size != size:
            raise ValueError("Unexpected Wikipedia archive")
        with tar.extractfile(member) as src, data.open("wb", buffering=2**22) as dst:
            for line in src:
                dst.write(line)
                offsets.append(offsets[-1] + len(line))
    if len(offsets) != count + 1 or offsets[-1] != size:
        raise ValueError("Wikipedia corpus and index have different sizes")
    data.replace(folder / "passages.jsonl")
    with (folder / "offsets.tmp").open("wb") as f:
        offsets.tofile(f)
    (folder / "offsets.tmp").replace(folder / "offsets.u64")


def prepare(base, smoke):
    """Only the smoke stage may download. Full rechecks exactly the same files."""
    from huggingface_hub import hf_hub_download

    root = base / REVISION
    root.mkdir(exist_ok=True, parents=True)
    total = sum(size for entry in INPUTS.values() for size, _ in entry["files"].values())
    if smoke and shutil.disk_usage(root).free < total + CORPUS_BYTES + 10 * 2**30:
        raise OSError("Insufficient space for Wikipedia and model downloads")
    for key, entry in INPUTS.items():
        spec = entry.copy()
        for name, (size, digest) in spec.pop("files").items():
            path = root / key / name
            print("Checking", path, size, flush=True)
            if smoke and not path.exists():
                hf_hub_download(filename=name, local_dir=root / key, token=False, **spec)
            verify(path, size, digest)
    folder = root / "corpus"
    if smoke:
        unpack(folder)
    if (folder / "passages.jsonl").stat().st_size != CORPUS_BYTES or (folder / "offsets.u64").stat().st_size != 8 * (
        PASSAGES + 1
    ):
        raise ValueError("Incomplete Wikipedia unpack")
    return root


def vector_blocks(parts, count=PASSAGES, width=768, block=524288):
    """Read the pinned FAISS IndexFlatIP across a split inside a row, with bounded memory."""
    import numpy as np

    with ExitStack() as stack:
        sources = iter(stack.enter_context(p.open("rb", buffering=2**20)) for p in parts)
        src = next(sources)
        header = struct.Struct("<4siqqq?iQ")
        magic, d, n, _, _, trained, metric, elements = header.unpack(src.read(header.size))
        if (magic, d, n, trained, metric, elements) != (b"IxFI", width, count, True, 0, count * width):
            raise ValueError("Expected the pinned, trained FlatIP index")
        for start in range(0, n, block):
            values = np.empty((min(n - start, block), d), dtype="<f4")
            remaining = memoryview(values).cast("B")
            while remaining:
                consumed = src.readinto(remaining)
                if consumed == 0:
                    src = next(sources, None)
                    if src is None:
                        raise ValueError("Short Wikipedia index")
                remaining = remaining[consumed:]
            yield start, values
        if src.read(1) or next(sources, None) is not None:
            raise ValueError("Unexpected trailing index data")
