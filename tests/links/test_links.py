import hashlib
from pathlib import Path
import runpy
import tempfile
import unittest

import check_links


class LinkTests(unittest.TestCase):
    def test_local_anchors_images_and_references(self):
        docs = {"README.md": """[A](docs/Guide%20A.md#первый-раздел)
[B](<docs/Guide A.md#первый-раздел-1> "title")
![Image](img/a(b).png)
[C][place]
[place]: docs/Guide%20A.md#manual
[Setext](docs/Guide%20A.md#setext)
[Dir](docs/)
<a href="docs/Guide%20A.md">guide</a>
""", "docs/Guide A.md": """# Первый раздел
# Первый раздел
<a name="manual"></a>
Setext
------
[Home](../README.md)
"""}
        self.assertEqual(check_links.check(docs, {*docs, "img/a(b).png"}), [])

    def test_reject_broken_local_targets(self):
        for link in ("[a](#missing)", "![a](doc/a.png)", "[a](../README.md)",
                     "[a](readme.md)", "[a](README.md#missing)", "[a](d%6Fc/a.md)",
                     "<img src='missing.png'>", "[a][x]\n[x]: missing.md"):
            with self.subTest(link=link):
                self.assertTrue(check_links.check({"README.md": link}, {"README.md"}))

    def test_code_comments_and_external_urls(self):
        text = """`[ignored](missing)`
~~~md
[x](missing)
~~~
<!-- [a](missing) -->
[remote](https://example.org/a#b)
[upstream](https://github.com/ggml-org/llama.cpp/blob/aa16847/README.md)
[release](https://github.com/rislanov/qwenstein/tree/v0.1.0/docs)
[mail](mailto:test@example.org)
"""
        self.assertEqual(check_links.check({"README.md": text}, {"README.md"}), [])

    def test_reject_same_repository_commit_links(self):
        for url in (
            "https://github.com/rislanov/qwenstein/blob/0123456/README.md#readme",
            "https://github.com/rislanov/qwenstein/tree/0123456789abcdef0123456789abcdef01234567",
            "https://www.github.com/rislanov/qwenstein/blob/0123456/README.md",
            "https://raw.githubusercontent.com/rislanov/qwenstein/0123456/README.md",
            "https://github.com/rislanov/qwenstein/commit/0123456",
            "https://github.com/rislanov/qwenstein/raw/0123456/README.md",
            "https://github.com/rislanov/qwenstein/blame/0123456/README.md",
        ):
            with self.subTest(url=url):
                self.assertEqual(check_links.check({"README.md": f"[Archived]({url})"}, {"README.md"}),
                                 [f"README.md: {url}"])


class FixtureTests(unittest.TestCase):
    def test_bytes_and_path(self):
        script = Path(__file__).resolve().parents[2] / "scripts/check-fixtures.py"
        verify = runpy.run_path(str(script))["verify"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a").write_bytes(b"ok\n")
            digest = hashlib.sha256(b"ok\n").hexdigest()
            verify(root, {"a"}, "a", digest, 3)
            for name, sha, size in [("a", "0" * 64, 3), ("a", digest, 4),
                                    ("../a", digest, 3), ("A", digest, 3)]:
                with self.assertRaises(ValueError):
                    verify(root, {"a"}, name, sha, size)
            (root / "a").write_bytes(b"ok\r\n")
            with self.assertRaises(ValueError):
                verify(root, {"a"}, "a", digest)

    def test_notice_requires_every_vendored_file(self):
        parse = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/check-fixtures.py"))["vendor"]
        row = "vendors/cuda.h | ggml/vendors/cuda.h | " + "0" * 64
        self.assertEqual(parse(row, {"vendors/cuda.h"}), {"vendors/cuda.h": "0" * 64})
        for text in ("", row + "\n" + row, row[:-1], row.replace("vendors", "other")):
            with self.assertRaises(ValueError):
                parse(text, {"vendors/cuda.h"})
