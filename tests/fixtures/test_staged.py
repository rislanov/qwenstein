"""Verify the active checkout bytes against the frozen fixture digests."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = {
    "tests/fixtures/fixture_4k.json": ("0cf4ca9dcfc00ec1a114120ef46234a9e18aa7abbaf514cb06eb3d8e8b4743d0", 20322),
    "tests/fixtures/rope.json": ("30c332587d3bd231481bfc0a269c3926fea28b3393d041694f5237ccfb31dcef", 11542),
    "tools/vram_hold.cu": ("27058221950ba0dbcce85ac081090befe24919393547f1db367fa5dbc8622d66", 732),
    "tests/regression/reference.json": ("e2bf867df7cc300cf28f59e1b8a186f29438787913b27e14b49654b94ecfedd5", 344),
    "tests/quality/kld/corpus.json": ("2201766279504b2c4c708121048cb249afeeb07d90800ab4895d5e883a220cdb", 207184),
    "tests/quality/kld/n0.json": ("d6631423f35af265e3ac618383a24a2504ce1e8fc12d502d9615a9d0e3c4cbc6", 2885),
    "tests/quality/kld/thresholds.json": ("e13ef84d29ab38e05894ada3dbe7a4ede71453ae0dd113a5f76bab79309280a2", 711),
}


class StagedFiles(unittest.TestCase):
    def test_unchanged_reference_bytes_and_lock(self):
        entries = json.loads((ROOT / "inputs.lock.json").read_bytes())["files"]
        for path, (digest, size) in FIXTURES.items():
            with self.subTest(path=path):
                pin, = [entry for entry in entries if entry["path"] == "qwenstein/" + path]
                self.assertEqual((pin["sha256"], pin["size"]), (digest, size))
                data = (ROOT / path).read_bytes()
                self.assertEqual((hashlib.sha256(data).hexdigest(), len(data)), (digest, size))
