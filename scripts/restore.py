"""Restore pinned inputs into a clean workspace containing a qwenstein clone."""
import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from g9 import chain_bytes
from references import LOGIT_SCOPES, QUICK, check_tools, generate

LOGITS = "Full KLD CPU logits"
GGUF = "GGUF weights"
G9 = "qwenstein-artifacts/g9-input-131072/chain.json"
ORACLE = "qwenstein-m3-oracle-e45bb95"


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path} (expected {entry['sha256']}, got {actual})")


def publish(staging, dest):
    # Windows rename and POSIX link fail if the destination already exists.
    if os.name == "nt":
        os.rename(staging, dest)
    else:
        os.link(staging, dest)
        staging.unlink()


def download_gguf(dest, entry, *, offline=False):
    part = dest.with_suffix(".gguf.partial")
    if part.is_symlink():
        raise ValueError(f"partial shard must be a regular file: {part}")
    if part.exists():
        origin = str(part)
        try:
            verify(part, entry)
        except ValueError as error:
            raise ValueError(f"{error}. If no download is running, move the partial file aside and retry.") from error
    else:
        origin = entry.get("url")
        if offline or not origin:
            raise FileNotFoundError(f"Missing verified shard: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(dest.parent).free < entry["size"]:
            raise ValueError("not enough free space for missing shard")
        output = part.open("xb")
        try:
            with output:
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError(dest)
                deadline = monotonic() + 4 * 3600
                with urlopen(origin, timeout=60) as response:
                    while True:
                        # A buffered read can wait forever on a trickling connection.
                        data = response.read1(1024 * 1024)
                        if monotonic() > deadline or output.tell() + len(data) > entry["size"]:
                            raise ValueError("download exceeded time or size limit")
                        if not data:
                            break
                        output.write(data)
            verify(part, entry)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    # A failed publication leaves the verified bytes available for a retry.
    publish(part, dest)
    return origin


def logit_path(name):
    # The capture tool writes ref_cpu/<set>/<sequence>.bin in its work directory.
    path = Path(name)
    if path.parent.parent.name != "ref_cpu" or path.suffix != ".bin":
        raise ValueError(f"Unexpected KLD file: {name}")
    return Path("ref_cpu") / path.parent.name / path.name


def restore(root, caches, entries, offline):
    if not entries:
        raise ValueError("Empty lock")
    seen = set()
    for entry in entries:
        name = entry["path"]
        path = root / name
        if (not name or name.casefold() in seen or Path(name).anchor
                or ".." in Path(name).parts or not path.resolve().is_relative_to(root.resolve())):
            raise ValueError(f"Invalid or duplicate path: {name}")
        seen.add(name.casefold())

    sources = {}
    missing = []
    pending = []
    for entry in entries:
        name = entry["path"]
        dest = root / name
        if dest.exists():
            verify(dest, entry)
            sources[name] = str(dest)
            continue
        if entry.get("source") == "git":
            missing.append(name)
            continue
        paths = [name]
        if entry.get("purpose") == LOGITS:
            paths.append(logit_path(name))
        source = next((base / path for base in caches for path in paths
                       if (base / path).is_file()), None)
        staged = entry.get("purpose") == GGUF and dest.with_suffix(".gguf.partial").is_file()
        if name != G9 and not source and not staged and (offline or not entry.get("url")):
            missing.append(name)
        else:
            pending.append((entry, source))
    if missing:
        raise FileNotFoundError("Missing inputs: " + ", ".join(missing)
                                + ". Provide the missing files with --cache or restore missing Git fixtures.")

    with ExitStack() as cleanup:
        for entry, source in pending:
            name = entry["path"]
            dest = root / name
            if source is None and entry.get("purpose") == GGUF:
                sources[name] = download_gguf(dest, entry, offline=offline)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                staging = Path(temp.name)
            cleanup.callback(staging.unlink, missing_ok=True)
            if source:
                data, origin = source.open("rb"), str(source)
            elif name == G9:
                data, origin = BytesIO(chain_bytes()), "generated from scripts/g9.py"
            else:
                data, origin = urlopen(entry["url"], timeout=120), entry["url"]
            with data:
                with staging.open("wb") as output:
                    shutil.copyfileobj(data, output, 1024 * 1024)
            try:
                verify(staging, entry)
            except ValueError as error:
                raise ValueError(f"{error}. Input {name} from {origin}.") from error
            publish(staging, dest)
            sources[name] = origin
    return sources


def restore_level(root, caches, entries, offline, level, llama):
    if level not in LOGIT_SCOPES:
        raise ValueError("Expected a CPU reference scope")
    if any(not e.get("sha256") for e in entries):
        raise ValueError("KLD calibration pending. No reference set is available for this corpus.")
    refs = [e for e in entries if e["purpose"] == LOGITS]
    other = [e for e in entries if e["purpose"] != LOGITS]
    try:
        # Explicit caches take precedence over the bundled ref_cpu tree.
        sources = restore(root, [*caches, ROOT / "tests/quality/kld"], refs, offline=True)
    except FileNotFoundError:
        pass
    else:
        return sources | restore(root, caches, other, offline)

    llama = llama or os.environ.get("LLAMA_SRC")
    if not llama:
        raise ValueError("Missing CPU logits. Set LLAMA_SRC or pass --llama-source to the pinned llama.cpp checkout.")
    llama = Path(llama).resolve(strict=True)
    check_tools(llama)
    sources = restore(root, caches, other, offline)
    shards = sorted(root / e["path"] for e in other if e["purpose"] == GGUF)
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        generate(work, llama, level, shards)
        for entry in refs:
            try:
                verify(work / logit_path(entry["path"]), entry)
            except (OSError, ValueError) as error:
                raise ValueError(f"{error}. Check the reference CPU and compiler.") from error
        restore(root, [work], refs, True)
    return sources | {e["path"]: "generated from pinned llama.cpp" for e in refs}


def install_wheels(root, entries):
    # These pinned Windows wheels have no .data relocation or entry points needed here.
    oracle = root / ORACLE
    dest = oracle / "deps"
    declared = {Path(e["path"]).name for e in entries
                if Path(e["path"]).parent == Path(oracle.name)}
    for file in oracle.iterdir():
        if file.is_symlink() or file.is_junction() or (file != dest and file.name not in declared):
            raise ValueError(f"Unexpected tokenizer entry: {file}")
    with TemporaryDirectory(dir=oracle) as tmp:
        staged = Path(tmp) / "deps"
        for entry in entries:
            if entry["source"] == "pypi":
                with ZipFile(root / entry["path"]) as wheel:
                    wheel.extractall(staged)
        publish_tree(staged, dest)


def publish_tree(staged, dest):
    if not dest.exists():
        staged.rename(dest)
        return
    expected = {p.relative_to(staged) for p in staged.rglob("*") if p.is_file()}
    actual = {p.relative_to(dest) for p in dest.rglob("*") if p.is_file()}
    if actual != expected or any((dest / p).read_bytes() != (staged / p).read_bytes()
                                 for p in expected):
        raise ValueError(f"Unexpected dependencies in {dest}")


def select_inputs(lock, scope):
    entries = lock["files"]
    if scope not in LOGIT_SCOPES:
        raise ValueError("Unknown reference scope")
    selected = {e["path"] for e in entries if e["purpose"] == "GGUF weights"}
    if len(selected) != 2:
        raise ValueError("Expected both locked GGUF shards")
    suffixes = ["/profiles/default.qprof", "/tests/quality/kld/corpus.json"]
    if scope == "regression":
        selected.update(e["path"] for e in entries if e["source"] == "pypi"
                        or Path(e["path"]).parent == Path(ORACLE))
        suffixes.extend(("/tests/regression/reference.json", "/g9-input-131072/chain.json"))
        suffixes.extend(f"/ref_cpu/{case}.bin" for case in QUICK)
    else:
        suffixes.extend(("/tests/quality/kld/n0.json", "/tests/quality/kld/thresholds.json"))
        refs = {e["path"] for e in entries if e["purpose"] == LOGITS}
        if len(refs) != 20:
            raise ValueError("Expected 20 locked Full KLD references")
        selected.update(refs)
    for suffix in suffixes:
        match, = [entry["path"] for entry in entries if entry["path"].endswith(suffix)]
        selected.add(match)
    return [entry for entry in entries if entry["path"] in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="append", type=Path, default=[])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--llama-source", type=Path,
                        help="pinned llama.cpp checkout for reference generation (default LLAMA_SRC)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--regression", action="store_true", help="restore inputs for the regression run")
    mode.add_argument("--kld", action="store_true", help="prepare the complete Full KLD reference set")
    args = parser.parse_args()
    lock = json.loads((ROOT / "inputs.lock.json").read_bytes())
    if ROOT.name != "qwenstein":
        parser.error("Use a clean clone named qwenstein inside a dedicated workspace")
    scope = "regression" if args.regression else "kld"
    try:
        entries = select_inputs(lock, scope)
        sources = restore_level(ROOT.parent, args.cache, entries, args.offline, scope, args.llama_source)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Restore failed: {error}\n")
    if args.regression:
        install_wheels(ROOT.parent, entries)
    print(json.dumps(sources, indent=2))
    print(f"Verified {len(entries)} inputs")


if __name__ == "__main__":
    main()
