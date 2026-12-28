import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import windows_build as wb
import native_cache as cache
import package_windows as package


class WindowsBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "test.zip"
        self.out = self.root / "out"

    def extract(self, names, **changes):
        with zipfile.ZipFile(self.archive, "w") as z:
            for name in names:
                item = zipfile.ZipInfo()
                item.filename = "test/" + name
                z.writestr(item, "bytes")
        record = wb.record(self.archive)
        wb.extract(self.archive, record | changes, self.out)

    def test_reject_archive(self):
        for changes in ({"size": 1}, {"sha256": "0"*64}):
            with self.assertRaises(ValueError):
                self.extract(["ok"], **changes)
            self.assertFalse(self.out.exists())
        for names in (["../bad"], ["x", "X"], ["a/../../bad"], ["C:/bad"], ["a\\bad"]):
            with self.assertRaises(ValueError):
                self.extract(names)

    def test_tree(self):
        self.extract(["bin/tool", "include/header"])
        files = wb.inventory(self.out)
        wb.verify(self.out, files)
        tool = self.out / "bin/tool"
        tool.write_bytes(b"byteS")
        with self.assertRaises(ValueError):
            wb.verify(self.out, files)
        tool.unlink()
        with self.assertRaises(ValueError):
            wb.verify(self.out, files)

    def test_cuda_targets(self):
        targets = ("86", "89")
        images = [sm + "-real" for sm in targets]
        cmake = (cache.ROOT / "native/cuda/CMakeLists.txt").read_text(encoding="utf-8")
        helper = (cache.ROOT / "scripts/build-vram-hold.ps1").read_text(encoding="utf-8")
        self.assertIn('"' + ";".join(images) + '"', cmake)
        self.assertIn("-".join(images), cache.ORIGIN)
        for sm in targets:
            self.assertIn(f"-gencode=arch=compute_{sm},code=sm_{sm}", helper)

    def test_key(self):
        for name in cache.INPUTS:
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("original")
        for folder in cache.TREES:
            path = self.root / folder
            path.mkdir(exist_ok=True, parents=True)
            (path / "test.h").write_text("original")
        key = cache.key(self.root, ["sdk", "compiler"])
        self.assertEqual(key, cache.key(self.root, ["sdk", "compiler"]))
        self.assertNotEqual(key, cache.key(self.root, ["sdk2", "compiler"]))
        for path in self.root.rglob("*"):
            if path.is_file():
                path.write_text("changed")
                self.assertNotEqual(key, cache.key(self.root, ["sdk", "compiler"]))
                path.write_text("original")

    def test_cache(self):
        src = self.root / "src"
        src.mkdir()
        for name in cache.NATIVE:
            (src / name).write_text(name)
        cache.save(src, self.out, "key")
        cache.check(self.out, "key")
        with self.assertRaises(ValueError):
            cache.check(self.out, "other")
        for name in ("qwenstein_backend.dll", "qwenstein_ggml.lib", "extra.exe", "manifest.json"):
            path = self.out / name
            original = path.read_bytes() if path.exists() else None
            if name.endswith(".lib"):
                path.unlink()
            else:
                path.write_text("{}")
            with self.assertRaises(ValueError):
                cache.restore(self.out, "key", self.root / "bin")
            self.assertFalse((self.root / "bin").exists())
            if original is None:
                path.unlink()
            else:
                path.write_bytes(original)

    def test_build_environment(self):
        for flag in ("CL", "CXXFLAGS", "NVCC_PREPEND_FLAGS", "CMAKE_TOOLCHAIN_FILE", "CUDAFLAGS"):
            with self.assertRaises(ValueError):
                cache.check_environment({flag: "override"})
        cache.check_environment({"PATH": "tools"})

    def test_cargo_stamp(self):
        for name in ("qwenstein-abc/output", "qwenstein/abc/run/stdout"):
            path = self.root / name
            path.parent.mkdir(parents=True)
            path.write_text("cargo::rustc-env=QWENSTEIN_BUILD_COMMIT=abc")
            cache.check_stamp(self.root, "abc")
            with self.assertRaises(ValueError):
                cache.check_stamp(self.root, "other")
            path.unlink()

    def test_zip_quickstart(self):
        for name in cache.NATIVE:
            (self.root / name).write_bytes(b"x")
        (self.root / "qwenstein.exe").write_bytes(b"sha")
        data = cache.package_inputs(cache.ROOT, self.root, "sha", "a" * 64)
        package.check_inputs(self.root, data, "sha", package.BIN + package.SOURCE)
        for name in ("scripts/download-model.ps1", "inputs.lock.json", "START.txt"):
            self.assertIn(name, data["files"])
            data["files"][name]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, name):
                package.check_inputs(self.root, data, "sha", package.BIN + package.SOURCE)
            data["files"][name] = wb.record(package.source(self.root, name))

        with zipfile.ZipFile(self.archive, "w") as archive:
            for name in data["files"]:
                archive.write(package.source(self.root, name), name)
        package.verify_zip(self.archive, data["files"], self.out)
        guide = (self.out / "START.txt").read_text(encoding="utf-8")
        lock = json.loads((self.out / "inputs.lock.json").read_bytes())
        for shard in (f for f in lock["files"] if f["purpose"] == "GGUF weights"):
            self.assertIn(shard["url"], guide)
            self.assertIn(f"Join-Path $modelDir '{Path(shard['path']).name}'", guide)
        choices = [line for line in guide.splitlines() if line.startswith("$modelDir = ")]
        self.assertEqual(len(choices), 3)
        self.assertTrue(choices[0].startswith("$modelDir = '"))
        self.assertNotIn("download-model.ps1", "\n".join(choices))
        first = next(f for f in lock["files"] if f["purpose"] == "GGUF weights")
        folder = "..\\" + str(Path(first["path"]).parent).replace("/", "\\")
        self.assertEqual(choices[1], f"$modelDir = '{folder}'")
        self.assertIn(r".\qwenstein.exe download-model" + "\n", guide)
        self.assertIn(r".\qwenstein.exe download-model --model-dir $modelDir", guide)
        self.assertEqual(guide.count("if ($LASTEXITCODE -ne 0)"), 2)
        for step in ("$PSVersionTable.PSVersion", "sm_86", "sm_89", "10240 MiB", "CPU placement",
                     r".\qwenstein.exe serve $first $second 8080 131072", "GGUF verification cache hit",
                     "http://127.0.0.1:8080/v1/models", "http://127.0.0.1:8080/v1/chat/completions",
                     "RawContentStream.ToArray()", "$reply.choices[0].message.content", "Ctrl+C"):
            self.assertIn(step, guide)

    def test_package(self):
        self.assertEqual(set(cache.DLLS), {"qwenstein_backend.dll", "qwenstein_ggml.dll", "cudart64_13.dll"})
        self.assertFalse(any("cublas" in name.lower() for name in package.BIN))
        for name in package.BIN:
            (self.root / name).write_bytes(b"x")
        files = cache.selected(self.root, package.BIN)
        data = dict(source_sha="sha", native="b" * 64, files=files)
        package.check_inputs(self.root, data, "sha", package.BIN)
        for name in ("cublas64_13.dll", "cublasLt64_13.dll"):
            extra = self.root / name
            extra.write_bytes(b"foreign")
            with self.assertRaises(ValueError):
                package.check_inputs(self.root, data, "sha", package.BIN)
            extra.unlink()
        with self.assertRaises(ValueError):
            package.check_inputs(self.root, data, "other", package.BIN)
        for extra in ({"native": "not a digest"}, {"local_path": "secret"}):
            with self.assertRaises(ValueError):
                package.check_inputs(self.root, data | extra, "sha", package.BIN)
        for name in ("qwenstein_backend.dll", "ARM-LICENSE.txt"):
            (self.root / name).unlink()
            with self.assertRaises(FileNotFoundError):
                package.check_inputs(self.root, data, "sha", package.BIN)
            (self.root / name).write_bytes(b"x")
        with zipfile.ZipFile(self.archive, "w") as z:
            for name in package.BIN:
                z.write(self.root / name, name)
            z.writestr("extra.exe", b"x")
        with self.assertRaises(ValueError):
            package.verify_zip(self.archive, files, self.out)


if __name__ == "__main__":
    unittest.main()
