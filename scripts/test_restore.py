import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import restore as r
from restore import restore


class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.source = self.cache / "ids.json"
        self.source.write_bytes(b"123")
        self.out = self.root / "out"
        self.entry = dict(path="ids.json", size=3, sha256=hashlib.sha256(b"123").hexdigest())

    def run_restore(self, *entries):
        restore(self.out, [self.cache], entries or [self.entry], offline=True)

    def test_restore_and_verify_without_source(self):
        self.run_restore()
        self.source.unlink()
        self.run_restore()
        self.assertEqual((self.out / "ids.json").read_bytes(), b"123")

    def test_reject_wrong_bytes_before_publication(self):
        for bad in [b"321", b"12"]:
            self.source.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.run_restore()
            self.assertFalse((self.out / "ids.json").exists())

    def test_never_overwrite_existing_data(self):
        self.run_restore()
        path = self.out / "ids.json"
        path.write_bytes(b"456")
        with self.assertRaises(ValueError):
            self.run_restore()
        self.assertEqual(path.read_bytes(), b"456")

    def test_missing(self):
        self.source.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_restore()

    def test_verified_weight_download_can_republish_offline(self):
        entry = dict(self.entry, path="model.gguf", purpose="GGUF weights",
                     url="https://example.invalid/model.gguf")
        shard = self.out / entry["path"]
        publish = "rename" if r.os.name == "nt" else "link"
        with (patch.object(r, "urlopen", return_value=BytesIO(b"123")),
              patch.object(r.os, publish, side_effect=OSError("publication failed")),
              self.assertRaisesRegex(OSError, "publication failed")):
            restore(self.out, [], [entry], offline=False)
        self.assertFalse(shard.exists())
        partial = shard.with_suffix(".gguf.partial")
        self.assertEqual(partial.read_bytes(), b"123")
        with patch.object(r, "urlopen", side_effect=AssertionError("offline download")):
            restore(self.out, [], [entry], offline=True)
        self.assertEqual(shard.read_bytes(), b"123")
        self.assertFalse(partial.exists())
        shard.unlink()
        partial.write_bytes(b"12")
        with self.assertRaisesRegex(ValueError, "no download is running"):
            restore(self.out, [], [entry], offline=True)
        self.assertEqual(partial.read_bytes(), b"12")

    def test_missing_local_input_blocks_downloads(self):
        entries = [dict(self.entry, path="model.gguf", url="https://example.invalid/model"),
                   dict(self.entry, path="required-local.json", source="local")]
        with patch.object(r, "urlopen") as public:
            with self.assertRaisesRegex(FileNotFoundError, r"required-local[.]json.*--cache"):
                restore(self.out, [], entries, False)
            public.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_scopes_select_registered_inputs(self):
        lock = json.loads((r.ROOT/"inputs.lock.json").read_bytes())
        regression = r.select_inputs(lock, "regression")
        self.assertEqual([entry["path"] for entry in regression if entry["source"] == "local"
                          and entry["purpose"] != r.LOGITS], [r.G9])
        full_kld = r.select_inputs(lock, "kld")
        quick = [e for e in regression if e["purpose"] == "Full KLD CPU logits"]
        self.assertEqual({"/".join(e["path"].split("/")[-2:]) for e in quick},
                         {"code/0.bin", "tools/0.bin", "prose_ru/0.bin"})
        self.assertEqual(sum(e["purpose"] == "Full KLD CPU logits" for e in full_kld), 20)
        self.assertEqual(len(full_kld), 26)
        self.assertFalse("releases" in lock)
        self.assertFalse(any("release" in e for e in lock["files"]))
        self.assertTrue(all(e in full_kld for e in quick))
        self.assertEqual({Path(e["path"]).name for e in full_kld if e["source"] == "git"},
                         {"corpus.json", "n0.json", "thresholds.json", "default.qprof"})
        self.assertEqual({entry["path"] for entry in regression if entry["source"] == "git"},
                         {"qwenstein/profiles/default.qprof", "qwenstein/tests/quality/kld/corpus.json",
                          "qwenstein/tests/regression/reference.json"})
        self.assertTrue(any(entry["source"] == "pypi" for entry in regression))
        for entry in regression:
            self.assertNotIn(entry["purpose"], ("Derived 64K tape", "Live DOM observation"))
        self.assertFalse(any(entry["source"] == "pypi" for entry in full_kld))

    def test_cli_requires_scope_and_only_installs_relevant_dependencies(self):
        repo = self.root / "qwenstein"
        repo.mkdir()
        (repo / "inputs.lock.json").write_bytes((r.ROOT / "inputs.lock.json").read_bytes())
        for scope, count in (("--regression", 1), ("--kld", 0)):
            with patch.object(r, "ROOT", repo), patch.object(r, "restore_level", return_value={}), patch.object(r, "install_wheels") as wheels, \
                    patch.object(sys, "argv", ["restore.py", scope]):
                r.main()
                self.assertEqual(wheels.call_count, count)
        with patch.object(sys, "argv", ["restore.py"]), self.assertRaises(SystemExit):
            r.main()

    def test_bundled_logits_restore_offline(self):
        lock = json.loads((r.ROOT / "inputs.lock.json").read_bytes())
        for scope, count in (("regression", 3), ("kld", 20)):
            refs = [e for e in r.select_inputs(lock, scope) if e["purpose"] == r.LOGITS]
            dest = self.out / scope
            dest.mkdir(parents=True)
            (dest / "ids.json").write_bytes(b"123")
            with patch.object(r, "generate") as generate, patch.object(r, "urlopen") as network:
                fixture = dict(self.entry, source="git", purpose="fixture")
                sources = r.restore_level(dest, [], refs + [fixture], True, scope, None)
                generate.assert_not_called()
                network.assert_not_called()
            self.assertEqual(len(refs), count)
            for entry in refs:
                name = entry["path"]
                self.assertEqual(Path(sources[name]), r.ROOT / "tests/quality/kld" / r.logit_path(name))
                r.verify(dest / name, entry)

    def test_uncalibrated_sets_fail_before_any_download(self):
        with patch.object(r, "urlopen") as network, self.assertRaisesRegex(ValueError, "calibration pending"):
            r.restore_level(self.out, [], [dict(self.entry, sha256=None)], False, "kld", None)
        network.assert_not_called()

    def test_g9_regenerates_offline_and_rejects_drift(self):
        lock = json.loads((r.ROOT/"inputs.lock.json").read_bytes())
        entry, = [item for item in lock["files"] if item["path"].endswith("/g9-input-131072/chain.json")]
        with self.assertRaises(ValueError):
            self.run_restore(dict(entry, sha256="0"*64))
        path = self.out / entry["path"]
        self.assertFalse(path.exists())
        self.run_restore(entry)
        r.verify(path, entry)
        self.assertEqual(json.loads(path.read_bytes())["n"], 126976)

    def test_logits_restore_never_downloads_private_data_and_reuses_verified_files(self):
        refs = [dict(self.entry, path=f"archive/ref_cpu/{group}/0.bin", source="local",
                     purpose="Full KLD CPU logits") for group in ("code", "tools", "prose_ru")]
        models = [dict(self.entry, path=f"model-{n}.gguf", source="url", purpose="GGUF weights",
                       url="https://example.invalid") for n in (1, 2)]
        def build(work, llama, scope, shards):
            self.assertEqual(scope, "regression")
            self.assertEqual(shards, [self.out / model["path"] for model in models])
            for ref in refs:
                path = work / "ref_cpu" / Path(ref["path"]).relative_to("archive/ref_cpu")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"123")
        # Simulate an incomplete checkout to exercise the generation fallback.
        self.enterContext(patch.object(r, "ROOT", self.root))
        args = (self.out, [self.cache], models + refs, False, "regression")
        with patch.object(r, "check_tools"), patch.object(r, "generate", side_effect=build) as generate, \
                patch.object(r, "urlopen") as network, patch("restore.subprocess.check_output") as gh, \
                patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "LLAMA_SRC"):
                r.restore_level(*args, None)
            network.assert_not_called()
            for model in models:
                (self.cache/model["path"]).write_bytes(b"123")
            refs[-1]["sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                r.restore_level(*args, self.cache)
            self.assertFalse((self.out / "archive").exists())
            refs[-1]["sha256"] = self.entry["sha256"]
            r.restore_level(*args, self.cache)
            r.restore_level(*args, None)
            self.assertEqual(generate.call_count, 2)
            for entry in refs:
                r.verify(self.out / entry["path"], entry)
            (self.out / refs[0]["path"]).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                r.restore_level(*args, self.cache)
            self.assertEqual(generate.call_count, 2)
            network.assert_not_called()
            gh.assert_not_called()

    def test_capture_command_matches_locked_corpus_and_qkl2_sizes(self):
        import references
        lock = json.loads((r.ROOT / "inputs.lock.json").read_bytes())
        corpus = json.loads((r.ROOT / "tests/quality/kld/corpus.json").read_bytes())
        for scope, count in (("regression", 5952), ("kld", 43776)):
            work = self.root / scope
            work.mkdir()
            entries = r.select_inputs(lock, scope)
            shards = sorted(self.out / e["path"] for e in entries if e["purpose"] == "GGUF weights")
            with self.subTest(scope=scope), \
                    patch.object(references, "line_endings", return_value={}), \
                    patch.dict("os.environ", {"SYSTEMROOT": str(self.root), "GGML_BACKEND_PATH": "untrusted"}), \
                    patch("references.subprocess.run") as run:
                references.generate(work, self.cache, scope, shards)
                calls = run.call_args_list
                self.assertIn("-DGGML_CUDA=OFF", calls[0].args[0])
                self.assertEqual(calls[-2].args[0][1], "--self-test")
                command = calls[-1].args[0]
                self.assertEqual(command[1:4], ("record", "--backend", "cpu"))
                self.assertEqual(command[command.index("--model")+1], shards[0])
                self.assertEqual(command[command.index("--out")+1], work / "ref_cpu")
                self.assertNotIn("GGML_BACKEND_PATH", calls[-1].kwargs["env"])
                subset = json.loads(command[command.index("--corpus")+1].read_bytes())
                self.assertEqual(subset["score_from"], 64)
                sizes = {}
                positions = 0
                for group, sequences in subset["sets"].items():
                    for index, ids in enumerate(sequences):
                        self.assertEqual(ids, corpus["sets"][group][index])
                        positions += len(ids) - 64
                        sizes[f"{group}/{index}.bin"] = 12 + (len(ids)-64) * (4 + 256 * 6)
                self.assertEqual(positions, count)
                self.assertEqual(sizes, {e["path"].split("/ref_cpu/")[1]: e["size"]
                                         for e in entries if e["purpose"] == r.LOGITS})

    def test_undeclared_oracle_code(self):
        from restore import install_wheels
        oracle = self.root / "qwenstein-m3-oracle-e45bb95"
        (oracle / "deps").mkdir(parents=True)
        (oracle / "__init__.py").touch()
        with self.assertRaises(ValueError):
            install_wheels(self.root, [])
