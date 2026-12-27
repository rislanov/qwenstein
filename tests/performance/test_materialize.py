"""Synthetic private baseline reconstruction and rejection controls."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import materialize
import paired
from test_paired import A, samples


def digest(data):
    return hashlib.sha256(data).hexdigest()


class MaterializeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.draft, self.registration, self.output = (Path(folder.name) / n for n in ("draft", "rules", "full"))
        self.control = paired.draft(samples(), A)
        self.review = dict(reason="synthetic ±", series={
            key: dict(pairs=4, limits=dict.fromkeys(metrics, 0.05))
            for key, metrics in paired.WORKLOADS.items()})
        self.prepare()

    def prepare(self):
        self.draft.write_bytes(json.dumps(self.control, indent=2).encode())
        full = dict(self.control, review=self.review)
        self.expected = (json.dumps(full, sort_keys=True, separators=(",", ":")) + "\n").encode()
        self.rules = dict(draft_sha256=digest(self.draft.read_bytes()), review=self.review,
                          baseline_sha256=digest(self.expected))
        self.registration.write_bytes(json.dumps(self.rules).encode())
        self.pin = digest(self.registration.read_bytes())

    def reject(self):
        with self.assertRaises(ValueError):
            materialize.write(self.draft, self.registration, self.output, self.pin)
        self.assertFalse(self.output.exists())

    def test_full_bytes_and_exclusive_output(self):
        materialize.write(self.draft, self.registration, self.output, self.pin)
        self.assertEqual(self.output.read_bytes(), self.expected)
        self.output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            materialize.write(self.draft, self.registration, self.output, self.pin)
        self.assertEqual(self.output.read_bytes(), b"keep")

    def test_draft_and_registration_pins(self):
        self.draft.write_bytes(self.draft.read_bytes() + b" ")
        self.reject()
        self.prepare()
        self.rules["review"]["reason"] = "altered"
        self.registration.write_bytes(json.dumps(self.rules).encode())
        self.reject()
        self.pin = digest(self.registration.read_bytes())
        self.reject()

    def test_recomputed_summary_and_null_review(self):
        self.control["review"] = self.review
        self.prepare()
        self.reject()
        self.control["review"] = None
        self.control["summary"]["quick-4096"]["pairs"] = 5
        self.prepare()
        self.reject()

    def test_review_schema_and_limits(self):
        self.review["machine"] = "private"
        self.prepare()
        self.reject()
        del self.review["machine"]
        self.review["series"]["quick-4096"]["limits"]["quick_ms"] = 0
        self.prepare()
        self.reject()

    def test_strict_json(self):
        for value in (b'{"a":1,"a":1}', b'NaN', b'Infinity', b'-Infinity', b'1e999'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                materialize.parse(value)
