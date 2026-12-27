"""Load explicit, hash-verified regression inputs from the restored lockfile."""

import hashlib
import importlib
from importlib.metadata import distributions
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

from validate import digest, read, require


def generated_tapes(corpus):
    """Repeat the prefix for prefill. The final 2,048 decode IDs also occur in the prefix."""
    sets = read(corpus)["sets"]
    ids = [token for name in ("code", "tools", "prose_ru", "prose_en", "mixed4k")
           for sequence in sets[name] for token in sequence]
    prefix, targets = ids[:-2048], ids[-2048:]
    require(bool(prefix), "Incomplete tape corpus")
    cold = prefix * (262144 // len(prefix) + 1)
    return {depth: json.dumps(dict(capacity=depth, cold=cold[:depth-4096], targets=targets),
                              separators=(",", ":")).encode()
            for depth in (65536, 131072, 262144)}


def write_tapes(out, corpus, depths=(65536, 131072, 262144)):
    paths = {}
    for depth, raw in generated_tapes(corpus).items():
        if depth not in depths:
            continue
        paths[depth] = out / f"corpus-{depth}-2048.json"
        with paths[depth].open("xb") as stream:
            stream.write(raw)
    return paths


def registered_input(root, entry):
    path = (root / entry["path"]).resolve(strict=True)
    require(path.is_relative_to(root) and path.stat().st_size == entry["size"]
            and digest(path) == entry["sha256"], f"Input differs from the lockfile: {entry['path']}")
    return path


def verify_tokenizer_tree(root, entries, directory):
    deps = directory / "deps"
    declared = {Path(entry["path"]).name for entry in entries if Path(entry["path"]).parent.name == directory.name}
    for path in directory.iterdir():
        require(not path.is_symlink() and not path.is_junction() and (path == deps or path.name in declared),
                f"Unexpected tokenizer package entry: {path}")
    wheels = [registered_input(root, entry) for entry in entries if entry["source"] == "pypi"]
    require(bool(wheels), "Missing locked tokenizer wheels")
    expected = set()
    for wheel in wheels:
        with ZipFile(wheel) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                path = Path(member.filename)
                require(not path.is_absolute() and ".." not in path.parts and path not in expected,
                        f"Unexpected wheel member: {member.filename}")
                expected.add(path)
                installed = deps / path
                with archive.open(member) as verified:
                    require(not installed.is_symlink() and installed.resolve().is_relative_to(deps)
                            and digest(installed) == hashlib.file_digest(verified, "sha256").hexdigest(),
                            f"Tokenizer dependency drift: {installed}")
    actual = set()
    for path in deps.rglob("*"):
        require(not path.is_symlink() and not path.is_junction(), f"Linked tokenizer dependency: {path}")
        if path.is_file():
            actual.add(path.relative_to(deps))
    require(actual == expected, "Unexpected tokenizer dependency files")


def load_encoder(directory):
    deps = directory / "deps"
    installed = {dist.metadata["Name"].lower(): dist.version for dist in distributions(path=[str(deps)])}
    require(installed.get("tiktoken") == "0.11.0", "Install the locked tokenizer dependencies in oracle/deps")
    # Import the verified oracle as a package. The restore root stays off sys.path.
    package = ModuleType(directory.name)
    package.__path__ = [str(directory)]
    require(directory.name not in sys.modules, "Tokenizer oracle package was already imported")
    sys.modules[directory.name] = package
    sys.path.insert(0, str(deps))
    from tokenizers import AddedToken
    module = importlib.import_module(f"{directory.name}.tokenization_qwen4")
    config = read(directory / "tokenizer_config.json")
    config["added_tokens_decoder"] = {int(key): AddedToken(**value)
                                    for key, value in config["added_tokens_decoder"].items()}
    tokenizer = module.Qwen4Tokenizer(vocab_file=str(directory / "tiktoken.model"), **config)

    def encode(messages, tools):
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                             add_generation_prompt=True, enable_thinking=False)
    return encode


def load(root, lock):
    root = root.resolve(strict=True)
    entries = read(lock)["files"]

    def find(suffix):
        matches = [entry for entry in entries if entry["path"].endswith(suffix)]
        require(len(matches) == 1, f"Expected one locked input ending in {suffix}")
        return matches[0]

    models = sorted((entry for entry in entries if entry["purpose"] == "GGUF weights"), key=lambda item: item["path"])
    require(len(models) == 2, "Expected exactly two GGUF weights in the input lock")
    shards = [registered_input(root, entry) for entry in models]
    profile = registered_input(root, find("/profiles/default.qprof"))
    g9 = registered_input(root, find("/g9-input-131072/chain.json"))
    corpus = registered_input(root, find("/tests/quality/kld/corpus.json"))
    ref_files = [registered_input(root, find(f"/ref_cpu/{case}.bin")) for case in read(corpus)["quick"]]
    ref_dirs = {path.parent.parent for path in ref_files}
    require(len(ref_dirs) == 1 and len(set(ref_files)) == 3, "Expected all three Quick CPU references")
    ref, = ref_dirs
    oracle_files = [registered_input(root, find("/" + name)) for name in
                    ("encoding_qwen4.py", "tiktoken.model", "tokenization_qwen4.py", "tokenizer_config.json")]
    directories = {path.parent for path in oracle_files}
    require(len(directories) == 1, "Expected a single tokenizer oracle directory")
    directory, = directories
    verify_tokenizer_tree(root, entries, directory)
    return SimpleNamespace(shards=shards, profile=profile, g9=g9, corpus=corpus, ref=ref,
                           oracle=directory, encode=load_encoder(directory))
