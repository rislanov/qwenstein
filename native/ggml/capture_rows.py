"""Capture independent gguf-py FP32 decode fixtures for the pinned model."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


PIN = "aa16847d7c49c1094d076dc8e1cdd2413b485a98"
SHARDS = (
    "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
)
TYPES = (0, 1, 8, 12, 13, 14, 20, 23, 30)
EXPERTS = (
    "blk.0.ffn_gate_exps.weight",
    "blk.0.ffn_up_exps.weight",
    "blk.0.ffn_down_exps.weight",
)


def checked_hashes(paths):
    inputs = []
    for path, expected in zip(paths, SHARDS, strict=True):
        with path.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: expected {expected}, found {actual}")
        inputs.append({"filename": path.name, "sha256": actual})
    return inputs


def capture(checkout, shards, output):
    git = ["git", "-C", str(checkout)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN:
        raise ValueError(f"{checkout}: expected {PIN}, found {commit}")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "gguf-py"], check=True)
    inputs = checked_hashes(shards)
    sys.path.insert(0, str(checkout.resolve() / "gguf-py"))
    from gguf import GGUFReader
    from gguf.quants import dequantize
    import numpy as np

    readers = [GGUFReader(path) for path in shards]
    tensors = {tensor.name: tensor for reader in readers for tensor in reader.tensors}
    selected = {name: tensors[name] for name in EXPERTS}
    for kind in TYPES:
        candidates = [tensor for tensor in tensors.values() if int(tensor.tensor_type) == kind]
        tensor = min(candidates, key=lambda t: (int(t.shape[0]) not in (512, 2048), t.name))
        selected[tensor.name] = tensor

    output.mkdir(parents=True, exist_ok=True)
    entries = ["name\ttype_id\twidth\trow\toracle"]
    for tensor in selected.values():
        stored_rows = tensor.data.reshape(-1, tensor.data.shape[-1])
        for row in sorted({0, len(stored_rows) - 1}):
            raw_name = f"{tensor.name}.{row}.f32"
            expected = dequantize(stored_rows[row], tensor.tensor_type).astype("<f4", copy=False)
            expected.tofile(output / raw_name)
            entries.append(f"{tensor.name}\t{int(tensor.tensor_type)}\t{int(tensor.shape[0])}\t{row}\t{raw_name}")
    (output / "rows.tsv").write_text("\n".join(entries) + "\n", encoding="utf-8")
    provenance = {"gguf_py_commit": commit, "numpy": np.__version__, "shards": inputs}
    (output / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("shard_1", type=Path)
    parser.add_argument("shard_2", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    capture(arguments.llama_cpp, (arguments.shard_1, arguments.shard_2), arguments.output)
