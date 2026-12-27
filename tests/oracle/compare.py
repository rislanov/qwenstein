"""Compare Qwenstein's inventory with the pinned llama.cpp GGUF reader.

Usage: python tests/oracle/compare.py LLAMA_CHECKOUT QWENSTEIN_EXE SHARD1 SHARD2
The checkout must be at the revision named below and have NumPy installed.
Both full shard hashes are checked before the directory comparison.
"""

import csv
import hashlib
import io
from pathlib import Path
import subprocess
import sys


REVISION = "aa16847d7c49c1094d076dc8e1cdd2413b485a98"
SHA256 = (
    "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
)
HEADER = ["shard", "name", "type_id", "dimensions", "file_offset", "byte_size"]


def compare_inventories(expected, actual):
    if len(expected) != len(actual):
        raise ValueError(f"tensor count differs: expected {len(expected)}, got {len(actual)}")
    for index, (reference, candidate) in enumerate(zip(expected, actual)):
        if reference != candidate:
            raise ValueError(f"tensor {index} differs: reference={reference!r}, candidate={candidate!r}")


def main(checkout, executable, shard_paths):
    revision = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if revision != REVISION:
        raise ValueError(f"oracle revision differs: expected {REVISION}, got {revision}")
    subprocess.run(
        ["git", "-C", str(checkout), "diff", "--quiet", REVISION, "--", "gguf-py"],
        check=True,
    )
    sys.path.insert(0, str(checkout / "gguf-py"))
    from gguf import GGUFReader

    expected = []
    for shard, (path, expected_hash) in enumerate(zip(shard_paths, SHA256), start=1):
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(block)
        actual_hash = digest.hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"shard {shard} SHA-256 differs: expected {expected_hash}, got {actual_hash}")
        reader = GGUFReader(path)
        file_size = path.stat().st_size
        for tensor in reader.tensors:
            offset = int(tensor.data_offset)
            size = int(tensor.n_bytes)
            if offset < reader.data_offset or size <= 0 or offset + size > file_size:
                raise ValueError(f"invalid reference range for shard {shard}, tensor {tensor.name}")
            expected.append((shard, tensor.name, int(tensor.tensor_type),
                             tuple(int(dim) for dim in tensor.shape), offset, size))
        expected_count = (911, 1)[shard - 1]
        if len(reader.tensors) != expected_count:
            raise ValueError(f"shard {shard}: expected {expected_count} entries, got {len(reader.tensors)}")
        print(f"shard {shard}: SHA-256 {actual_hash}, {len(reader.tensors)} entries", flush=True)

    if len(expected) != 912:
        raise ValueError(f"expected 912 tensor entries, got {len(expected)}")
    ple = [row for row in expected if row[1] == "per_layer_token_embd.weight"]
    if len(ple) != 1 or ple[0][0] != 2:
        raise ValueError(f"PLE shard identity mismatch: {ple!r}")

    result = subprocess.run(
        [str(executable), "inspect", *(str(path) for path in shard_paths)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    lines = csv.reader(io.StringIO(result.stdout), delimiter="\t")
    if next(lines, None) != HEADER:
        raise ValueError("unexpected inspect output header")
    actual = []
    for row in lines:
        if len(row) != len(HEADER):
            raise ValueError(f"invalid inventory row: {row!r}")
        shard, name, type_id, dimensions, offset, size = row
        actual.append((int(shard), name, int(type_id),
                       tuple(int(dim) for dim in dimensions.split(",")), int(offset), int(size)))
    compare_inventories(expected, actual)
    reverse_result = subprocess.run(
        [str(executable), "inspect", *(str(path) for path in reversed(shard_paths))],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    if reverse_result.stdout != result.stdout:
        raise ValueError("reversed shard input order produced a different inventory")
    print("PASS: 912 tensor entries match pinned gguf-py exactly, including PLE shard and ranges")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    try:
        main(Path(sys.argv[1]), Path(sys.argv[2]), [Path(arg) for arg in sys.argv[3:]])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
