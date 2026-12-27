"""Offline invariants shared by the CPU recorder, Rust scorer and regression suite."""
from hashlib import sha256
import json
import unittest

import full_kld
import rebuild
import run

HERE = rebuild.HERE


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.raw = (HERE / "corpus.json").read_bytes()
        self.corpus = json.loads(self.raw)
        self.entries = json.loads((rebuild.ROOT / "inputs.lock.json").read_bytes())["files"]

    def test_sequences_and_geometry(self):
        self.assertEqual(rebuild.encode(self.corpus), self.raw)
        self.assertEqual(self.corpus["quick"], ["code/0", "tools/0", "prose_ru/0"])
        self.assertEqual(self.corpus["score_from"], 64)
        sets = self.corpus["sets"]
        self.assertEqual(list(sets), ["code", "tools", "prose_ru", "prose_en", "mixed4k"])
        lengths = {}
        for name, group in sets.items():
            self.assertEqual(len(group), 4)
            for i, ids in enumerate(group):
                self.assertEqual(len(ids), 4096 if name in ("code", "mixed4k") else 1024)
                self.assertTrue(all(type(t) is int and 0 <= t < 248320 for t in ids))
                lengths[f"{name}/{i}"] = len(ids)
        self.assertEqual(sum(lengths.values()), 45056)
        self.assertEqual(sum(n - 64 for n in lengths.values()), 43776)
        self.assertEqual(sum(lengths[k] - 64 for k in self.corpus["quick"]), 5952)
        refs = [e for e in self.entries if e["purpose"] == "Full KLD CPU logits"]
        self.assertEqual(len(refs), 20)
        self.assertEqual({e["path"]: e["size"] for e in refs},
                         {f"qwenstein-artifacts/ref_cpu/{k}.bin": 12 + 1540 * (n - 64) for k, n in lengths.items()})

    def test_calibration_is_one_complete_bundle(self):
        sha = sha256(self.raw).hexdigest()
        files = [HERE / "n0.json", HERE / "thresholds.json", run.REFERENCE]
        n0, limits, reference = [json.loads(p.read_bytes()) for p in files]
        self.assertEqual(sha256(files[1].read_bytes()).hexdigest(), full_kld.LIMITS_SHA)
        self.assertEqual(sha256(files[2].read_bytes()).hexdigest(), run.REFERENCE_SHA)
        missing = {e["path"] for e in self.entries if e["sha256"] is None}
        if limits.get("status") == "pending_calibration":
            marker = {"status": "pending_calibration", "corpus_sha256": sha}
            self.assertEqual([n0, limits, reference], [marker] * 3)
            self.assertEqual(missing, {f"qwenstein-artifacts/ref_cpu/prose_{lang}/{i}.bin"
                                       for lang in ("en", "ru") for i in range(4)})
        else:
            self.assertFalse(missing)
            self.assertEqual(n0["source"]["corpus_sha256"], sha)
            self.assertEqual(limits["corpus_sha256"], sha)
            self.assertEqual(limits["n0_sha256"], sha256(files[0].read_bytes()).hexdigest())
            self.assertEqual(set(reference), {"fixed-65536", "fixed-131072", "fixed-262144", "quick-4096"})
            for value in reference.values():
                self.assertRegex(value, r"^[a-f0-9]{64}$")
