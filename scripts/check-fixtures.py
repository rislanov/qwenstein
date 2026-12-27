"""Check the exact checkout bytes of tracked fixtures, transitive locks and vendored GGML."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
VENDOR = "native/third_party/ggml-cuda/"


def verify(root, tracked, name, digest, size=None):
    path = root / name
    if (name not in tracked or path.is_symlink() or not path.resolve().is_relative_to(root)
            or not path.is_file()):
        raise ValueError(f"Invalid fixture path: {name}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Wrong size: {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Wrong SHA-256: {name}")


def vendor(notice, files):
    pairs = re.findall(r"^([^ |\n]+) \| \S+ \| ([\da-f]{64})$", notice, re.M)
    hashes = dict(pairs)
    if not pairs or len(hashes) != len(pairs) or hashes.keys() != files:
        raise ValueError(f"Incomplete or duplicate GGML NOTICE: {hashes.keys() ^ files}")
    return hashes


def entries(tracked):
    lock = json.loads((ROOT / "inputs.lock.json").read_text(encoding="utf-8"))
    git = [entry for entry in lock["files"] if entry["source"] == "git"]
    names = {entry["path"] for entry in git}
    if not names or len(names) != len(git):
        raise ValueError("Empty or duplicate Git lock")
    for entry in lock["files"]:
        if entry["purpose"] == "Full KLD CPU logits":
            relative = Path(entry["path"]).relative_to("qwenstein-artifacts/ref_cpu")
            yield "tests/quality/kld/ref_cpu/" + relative.as_posix(), entry["sha256"], entry["size"]
            continue
        if entry["source"] not in ("git", "git-copy"):
            continue
        name = entry["origin"] if entry["source"] == "git-copy" else entry["path"]
        if name not in names or not name.startswith("qwenstein/") or type(entry["size"]) is not int:
            raise ValueError(f"Invalid Git fixture: {name}")
        yield name.removeprefix("qwenstein/"), entry["sha256"], entry["size"]

    notice = (ROOT / VENDOR / "NOTICE").read_text(encoding="utf-8")
    cmake = (ROOT / "native/ggml/CMakeLists.txt").read_text(encoding="utf-8")
    pin, = re.findall(r'set\(LLAMA_CPP_PIN "([a-f0-9]{40})"\)', cmake)
    if not notice.startswith("Unmodified GGML source from https://github.com/ggml-org/llama.cpp/tree/" + pin + "\n"):
        raise ValueError("GGML revision mismatch")
    files = {path.removeprefix(VENDOR) for path in tracked if path.startswith(VENDOR)}
    for name, digest in vendor(notice, files - {"NOTICE", ".gitattributes"}).items():
        yield VENDOR + name, digest


if __name__ == "__main__":
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")[:-1])
    checked = set()
    problems = []
    for entry in entries(tracked):
        try:
            verify(ROOT, tracked, *entry)
            checked.add(entry[0])
        except ValueError as error:
            problems.append(str(error))
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Verified {len(checked)} tracked files")
