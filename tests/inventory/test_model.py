import unittest
from pathlib import Path


class ModelInputs(unittest.TestCase):
    def test_runtime_requires_every_binary(self):
        from model import runtime_paths
        exe = Path("bin/qwenstein-tests.exe")
        for invalid in [[exe], [exe, exe]]:
            with self.assertRaises(ValueError):
                runtime_paths([dict(path=str(p), sha256="a" * 64) for p in invalid])
