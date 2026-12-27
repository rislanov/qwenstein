"""Stage only verified Windows runtime files and their license notices."""
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_cache import ROOT, NATIVE, LIBS, PACKAGE_SOURCES
from windows_build import inventory, record, verify

BIN = tuple(n for n in NATIVE if n not in LIBS) + ("qwenstein.exe",)
SOURCE = tuple(PACKAGE_SOURCES)
TARGET = "x86_64-pc-windows-msvc"
ZIP = "qwenstein-0.1.0-windows-x64-cuda13.zip"


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, encoding="utf-8").strip()


def rust_notices(dest):
    flags = ("--locked", "--features", "runtime")
    tree = run("cargo", "tree", *flags, "--target", TARGET, "-e", "normal",
               "--prefix", "none", "--format", "{p}")
    deps = {tuple(row.split()[:2]) for row in tree.splitlines()}
    deps.remove(("qwenstein", "v0.1.0"))
    metadata = json.loads(run("cargo", "metadata", *flags, "--format-version", "1",
                              "--filter-platform", TARGET))
    crates = {(p["name"], "v" + p["version"]): p for p in metadata["packages"]}
    dest.mkdir()
    # cargo tree excludes the standard library linked into the executable.
    rust = Path(run("rustc", "--print", "sysroot")) / "share/doc/rust"
    shutil.copyfile(rust / "COPYRIGHT-library.html", dest / "COPYRIGHT-library.html")
    if ("tiktoken-rs", "v0.12.1") not in deps:
        raise ValueError("Review tiktoken licenses for the new dependency tree")
    for name, version in sorted(deps):
        pkg = crates[name, version]
        folder = Path(pkg["manifest_path"]).parent
        license_file = folder / "LICENSE-MIT"
        if not license_file.exists():
            license_file = folder / "LICENSE"
        if name == "tiktoken-rs" and version == "v0.12.1":
            license_file = ROOT / "licenses/tiktoken-rs.txt"
            upstream = ROOT / "licenses/tiktoken.txt"
            if "Copyright (c) 2022 OpenAI" not in upstream.read_text(encoding="utf-8"):
                raise ValueError("Missing upstream tiktoken notice")
            shutil.copyfile(upstream, dest / "tiktoken-0.11.0.txt")
        text = license_file.read_text(encoding="utf-8")
        if ("MIT" not in pkg["license"] and pkg["license"] != "Zlib") or "copyright" not in text.lower():
            raise ValueError(f"Review license for {name} {version}")
        names = (a.split("<")[0].strip() for a in pkg["authors"])
        authors = ", ".join(n for n in names if n and "@" not in n)
        if not authors:
            authors = f"{name} contributors"
        (dest / f"{name}-{version}.txt").write_text(
            f"{name} {version} — {authors}\n\n{text}", encoding="utf-8")
    (dest / "dependencies.txt").write_text("".join(f"{n} {v}\n" for n, v in sorted(deps)))


def source(bin_dir, name):
    if name in BIN:
        return bin_dir / name
    return ROOT / PACKAGE_SOURCES[name]


def check_inputs(bin_dir, data, sha, names):
    if any(p.name.lower().startswith("cublas") and p.suffix.lower() == ".dll" for p in bin_dir.iterdir()):
        raise ValueError("Unexpected cuBLAS DLL in runtime directory")
    if set(data) != {"source_sha", "native", "files"} or not re.fullmatch("[0-9a-f]{64}", data["native"]):
        raise ValueError("Unexpected build metadata")
    if data["source_sha"] != sha or set(data["files"]) != set(names):
        raise ValueError("Unexpected build revision or file list")
    for name in names:
        if record(source(bin_dir, name)) != data["files"][name]:
            raise ValueError(f"Changed input: {name}")


def verify_zip(path, files, dest):
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError("Unexpected ZIP members")
        archive.extractall(dest)
    verify(dest, files)


def package(bin_dir, manifest, output):
    sha = run("git", "rev-parse", "HEAD")
    if run("git", "status", "--porcelain"):
        raise ValueError("Use a clean checkout")
    data = json.loads(manifest.read_bytes())
    check_inputs(bin_dir, data, sha, BIN + SOURCE)
    if sha.encode() not in (bin_dir / "qwenstein.exe").read_bytes():
        raise ValueError("Executable lacks the expected source SHA")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "stage"
        for name in BIN + SOURCE:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source(bin_dir, name), stage / name)
        verify(stage, data["files"])
        rust_notices(stage / "licenses")
        data["files"] = inventory(stage)
        result = Path(tmp) / "result"
        result.mkdir()
        path = result / ZIP
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name in data["files"]:
                z.write(stage / name, name)
        checksum = record(path)["sha256"]
        (result / "SHA256SUMS").write_text(f"{checksum}  {ZIP}\n", newline="\n")
        (result / "contents.json").write_text(json.dumps(data, indent=2))
        verify_zip(path, data["files"], Path(tmp) / "unpacked check")
        result.rename(output)
        print("ZIP SHA256", checksum)


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
