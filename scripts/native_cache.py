"""Content identities for trusted local or branch-scoped native builds."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from windows_build import digest, inventory, record, verify

ROOT = Path(__file__).resolve().parents[1]
TREES = ("native/ggml", "native/cuda", "native/third_party/ggml-cuda")
INPUTS = ("scripts/build.ps1", "scripts/native-cache.ps1", "scripts/native_cache.py",
          "scripts/prepare-cuda.ps1", "scripts/windows_build.py", "scripts/cuda-windows.lock.json",
          "licenses/ARM-LICENSE.txt")
DLLS = ("qwenstein_backend.dll", "qwenstein_ggml.dll", "cudart64_13.dll")
NOTICES = ("GGML-LICENSE.txt", "GGML-CUDA-NOTICE.txt", "ARM-LICENSE.txt")
CUDA_TERMS = ("cuda_cudart-LICENSE.txt",)
LIBS = ("qwenstein_backend.lib", "qwenstein_ggml.lib")
NATIVE = DLLS + NOTICES + CUDA_TERMS + LIBS + ("qwenstein-host.exe",)
PACKAGE_SOURCES = {
    name: name for name in ("LICENSE", "THIRD_PARTY.md", "profiles/default.qprof",
                            "profiles/cpu-host.json", "scripts/download-model.ps1", "inputs.lock.json")
}
PACKAGE_SOURCES["GGML-CUDA-MIT.txt"] = "native/third_party/ggml-cuda/LICENSE"
PACKAGE_SOURCES["START.txt"] = "scripts/windows-quickstart.txt"
ORIGIN = "windows-x64-msvc-release-avx2-86-real-89-real-v1"


def check_environment(env):
    overrides = {"CL", "_CL_", "LINK", "_LINK_", "CC", "CXX", "CFLAGS", "CXXFLAGS",
                 "CUDAFLAGS", "CUDAARCHS", "CUDACXX", "CUDAHOSTCXX", "LDFLAGS",
                 "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CUDATOOLKIT_ROOT"}
    for name, value in env.items():
        if value and (name.upper() in overrides or name.upper().startswith("CMAKE_")):
            raise ValueError(f"Clear {name} before using the native cache")


def check_stamp(build, sha):
    paths = [*build.glob("qwenstein-*/output"), *build.glob("qwenstein/*/run/stdout")]
    expected = f"cargo::rustc-env=QWENSTEIN_BUILD_COMMIT={sha}"
    if not any(expected in p.read_text(encoding="utf-8").splitlines() for p in paths):
        raise ValueError("Wrong Cargo SHA")


def key(root, versions):
    inputs = {p: record(root / p) for p in INPUTS}
    for name in TREES:
        inputs[name] = inventory(root / name)
    return digest([ORIGIN, versions, inputs])


def selected(folder, names):
    return {name: record(folder / name) for name in names}


def manifest(key_id, files):
    return dict(origin=ORIGIN, key=key_id, files=files)


def check(folder, key_id):
    path = folder / "manifest.json"
    data = json.loads(path.read_bytes())
    files = data.get("files", {})
    if set(files) != set(NATIVE) or data != manifest(key_id, files):
        raise ValueError("Unexpected native cache manifest")
    verify(folder, files | {"manifest.json": record(path)})
    return files


def copy_files(source, dest, files):
    dest.mkdir()
    for name in files:
        shutil.copyfile(source / name, dest / name)
    verify(dest, files)


def restore(folder, key_id, dest):
    files = check(folder, key_id)
    copy_files(folder, dest, files)


def save(source, folder, key_id):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "bundle"
        files = selected(source, NATIVE)
        copy_files(source, staged, files)
        (staged / "manifest.json").write_text(json.dumps(manifest(key_id, files)))
        check(staged, key_id)
        staged.rename(folder)


def package_inputs(root, bin_dir, sha, identity):
    if sha and sha.encode("ascii") not in (bin_dir / "qwenstein.exe").read_bytes():
        raise ValueError("Missing source SHA in built executable")
    names = tuple(n for n in NATIVE if identity or n not in CUDA_TERMS or (bin_dir / n).exists())
    native = selected(bin_dir, names)
    files = {k: v for k, v in native.items() if k not in LIBS}
    files["qwenstein.exe"] = record(bin_dir / "qwenstein.exe")
    for name, path in PACKAGE_SOURCES.items():
        files[name] = record(root / path)
    return dict(source_sha=sha, native=identity or digest(native), files=files)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "key":
        check_environment(os.environ)
        print(key(ROOT, args))
    elif action == "save":
        save(Path(args[0]), Path(args[1]), args[2])
    elif action == "restore":
        restore(Path(args[0]), args[1], Path(args[2]))
    elif action == "inputs":
        out = Path(args[0])
        if args[1]:
            check_stamp(out / "rust/release/build", args[1])
        data = package_inputs(ROOT, out / "bin", args[1], args[2])
        if args[3] != "True":
            data["source_sha"] = None
        (out / "package-inputs.json").write_text(json.dumps(data, indent=2))
    else:
        raise ValueError(action)
