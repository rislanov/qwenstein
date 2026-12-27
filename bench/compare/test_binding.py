"""Portable build and loaded-module checks using local fixtures."""
import json
from pathlib import Path
import tempfile
import unittest

import binding


class LocalBindingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.build = self.root/"build.json"
        self.exe = self.root/"qwenstein.exe"
        files = {}
        for name in ("qwenstein.exe", binding.BACKEND, "qwenstein_ggml.dll"):
            path = self.root/name
            path.write_bytes(name.encode())
            files[name] = dict(path=str(path), sha256=binding.digest(path))
        info = dict(files=files, settings={}, features=["runtime"], source_sha="b"*40,
                    profile_sha256=binding.digest(binding.plan.ROOT/"profiles/default.qprof"))
        self.build.write_text(json.dumps(info))
        self.cfg = dict(role="candidate", source_sha="b"*40, build=str(self.build), exe=str(self.exe),
                        build_sha256=binding.digest(self.build))

    def test_runtime_is_bound_to_manifest_and_revision(self):
        self.assertEqual(len(binding.runtime(self.cfg)), 3)
        for delta in (dict(source_sha="a"*40), dict(role="reference"), dict(build_sha256="0"*64)):
            with self.assertRaises(ValueError):
                binding.runtime(self.cfg | delta)

    def test_runtime_excludes_extra_and_modified_libraries(self):
        extra = self.root/"extra.dll"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            binding.runtime(self.cfg)
        extra.unlink()
        (self.root/binding.BACKEND).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed runtime"):
            binding.runtime(self.cfg)

    def test_loaded_backend_requires_registered_path_and_bytes(self):
        pins = binding.runtime(self.cfg)
        loaded = {str(self.root/name): sha for name, sha in pins.items()}
        binding.modules(self.exe, pins, loaded)
        key = str(self.root/binding.BACKEND)
        for changed in (loaded | {key: "a"*64}, loaded | {str(self.root/"other"/binding.BACKEND): pins[binding.BACKEND]},
                        {k: v for k, v in loaded.items() if k != key}):
            with self.assertRaisesRegex(ValueError, "module binding"):
                binding.modules(self.exe, pins, changed)
