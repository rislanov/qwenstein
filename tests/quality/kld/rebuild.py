"""Reconstruct the KLD corpus from reviewed source files. Requires tiktoken 0.11.0."""
import argparse
import ast
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ("src/llama-context.cpp", "src/llama-model.cpp",
           "ggml/src/ggml-cpu/ggml-cpu.c", "ggml/src/ggml-cpu/ops.cpp")
PROMPTS = ("two_tools_preserve", "two_tools_drop_old", "two_tools_revised_result",
           "two_tools_unmatched_order")
QUICK = ["code/0", "tools/0", "prose_ru/0"]


def tokenizer(oracle):
    import tiktoken
    if tiktoken.__version__ != "0.11.0":
        raise ValueError("Install tiktoken==0.11.0")
    pins = json.loads((ROOT / "inputs.lock.json").read_bytes())["files"]

    def verified(name):
        entry, = [e for e in pins if e["path"].endswith("/" + name)]
        raw = (oracle / name).read_bytes()
        if sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unexpected tokenizer asset: {name}")
        return raw

    # Read the pinned regex as data without importing external model code.
    tree = ast.parse(verified("tokenization_qwen4.py"))
    pattern, = [ast.literal_eval(node.value) for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "pat_str"
                                                        for x in node.targets)]
    lines = verified("tiktoken.model").splitlines()
    ranks = {b64decode(word, validate=True): int(rank) for word, rank in (line.split() for line in lines)}
    return tiktoken.Encoding("qwen4", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})


def build(llama, codec):
    def prefix(path, size, newline):
        text = path.read_text(encoding="utf-8").replace("\n", newline)
        ids = codec.encode_ordinary(text)[:size]
        if len(ids) != size:
            raise ValueError(f"Short input {path}: {len(ids)} tokens, expected {size}")
        if not text.encode().startswith(codec.decode_bytes(ids)):
            raise ValueError(f"Invalid token round trip: {path}")
        return ids

    code = [prefix(llama / name, 4096, "\r\n") for name in SOURCES]
    fixtures = json.loads((ROOT / "tests/fixtures/qwen4-protocol/fixtures.json").read_bytes())
    chats = [fixtures["prompts"][key]["ids"] for key in PROMPTS]
    tools = [sum(chats[i:] + chats[:i], [])[:1024] for i in range(4)]
    sets = {"code": code, "tools": tools}
    for lang in ("ru", "en"):
        sets["prose_" + lang] = [prefix(HERE / "text" / f"{lang}-{i}.md", 1024, "\n") for i in range(4)]
    sets["mixed4k"] = [code[i][2048:3072] + tools[i] + code[(i+1) % 4][3072:] + tools[(i+1) % 4]
                       for i in range(4)]
    return {"sets": sets, "quick": QUICK, "score_from": 64}


def encode(corpus):
    return (json.dumps(corpus, separators=(",", ":")) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Write to a new path instead of checking the tracked corpus")
    args = parser.parse_args()
    raw = encode(build(args.llama, tokenizer(args.oracle)))
    if args.out:
        with args.out.open("xb") as out:
            out.write(raw)
    elif raw != (HERE / "corpus.json").read_bytes():
        raise SystemExit("Corpus differs from the reviewed inputs")
    print("Reconstructed 20 sequences", sha256(raw).hexdigest())
