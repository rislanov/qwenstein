"""Extract reference top-two logit margins from the frozen QKL2 format."""

import argparse
import json
import math
from pathlib import Path
import struct


HEADER = struct.Struct("<4sII")
TOP = 256
ROW_BYTES = 4 + TOP * (4 + 2)
HALF_OFFSET = 4 + TOP * 4
TOP_TWO = struct.Struct("<ee")


def extract(reference, corpus):
    start = corpus["score_from"]
    for name, sequences in sorted(corpus["sets"].items()):
        for index, tokens in enumerate(sequences):
            path = reference / name / f"{index}.bin"
            data = path.read_bytes()
            count = len(tokens) - start
            if (count <= 0 or len(data) != HEADER.size + count * ROW_BYTES
                    or HEADER.unpack_from(data) != (b"QKL2", count, TOP)):
                raise ValueError(f"invalid QKL2 shape or format: {path}")
            for i in range(count):
                best, second = TOP_TWO.unpack_from(data, HEADER.size + i * ROW_BYTES + HALF_OFFSET)
                margin = best - second
                if not math.isfinite(margin) or margin < 0:
                    raise ValueError(f"invalid reference margin: {path} position {start + i}")
                yield {"set": name, "sequence": index, "pos": start + i, "margin": margin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("margins.jsonl"))
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    with args.out.open("w", encoding="utf-8", newline="\n") as output:
        for row in extract(args.reference, corpus):
            output.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
