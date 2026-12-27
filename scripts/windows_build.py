"""Offline integrity checks and preparation of the Windows CUDA redistributables."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request
import zipfile

LOCK = Path(__file__).with_name("cuda-windows.lock.json")
REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"


def record(path):
    with path.open("rb") as f:
        return dict(size=path.stat().st_size, sha256=hashlib.file_digest(f, "sha256").hexdigest())


def inventory(root):
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or p.is_junction():
            raise ValueError("Unexpected link")
        if p.is_file():
            result[p.relative_to(root).as_posix()] = record(p)
    return result


def verify(root, files):
    if not files or inventory(root) != files:
        raise ValueError("Incomplete or altered tree")


def extract(archive, component, root):
    if record(archive) != {k: component[k] for k in ("size", "sha256")}:
        raise ValueError("CUDA archive checksum or size mismatch")
    seen = set()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = item.orig_filename.rstrip("/").split("/")
            if (parts[0] != archive.stem or any(
                    not p or p.endswith((" ", ".")) or "\\" in p or ":" in p
                    for p in parts) or item.filename.casefold() in seen):
                raise ValueError(f"Invalid archive path: {item.filename}")
            seen.add(item.filename.casefold())
            if item.is_dir():
                continue
            dest = root.joinpath(*parts[1:])
            if dest.name.lower().startswith(("license", "eula")) and len(parts) == 2:
                dest = root / "licenses" / archive.stem / dest.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if dest.stat().st_size != item.file_size:
                raise ValueError("Short CUDA extraction")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_cuda(root):
    manifest = json.loads((root / "cuda.json").read_bytes())
    files = manifest["files"]
    if manifest["lock"] != record(LOCK) or digest(files) != json.loads(LOCK.read_bytes())["tree_sha256"]:
        raise ValueError("Wrong CUDA lock or toolkit")
    verify(root, files | {"cuda.json": record(root / "cuda.json")})


def prepare(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "cuda"
        for name, component in json.loads(LOCK.read_bytes())["components"].items():
            rel = component["relative_path"]
            print(name, component["version"], component["size"], flush=True)
            archive = Path(tmp) / Path(rel).name
            with urllib.request.urlopen(REDIST + rel, timeout=120) as src, archive.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            extract(archive, component, root)
        files = inventory(root)
        (root / "cuda.json").write_text(json.dumps(dict(lock=record(LOCK), files=files)))
        validate_cuda(root)
        root.rename(output)


if __name__ == "__main__":
    {"prepare": prepare, "validate": validate_cuda}[sys.argv[1]](Path(sys.argv[2]))
