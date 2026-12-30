"""Build a minimal WSL root from two user-supplied, pinned release archives."""

import hashlib
import io
import sys
import tarfile
from pathlib import Path

ALPINE = "2d7f46af9b7e86ad64ebeba3fe9b75b62dd5b259e708afb2ab21268f627696e5"
ARCHIVE = "36e0e3b5ab6675c37cbbb5311b46c295526e64d3bff998725e2dffe44f352383"
CLIENT = "a5aec7b867959070d398cee916a3f19522b37bdfa439a8ddd5e162eb885f8544"
CONFIG = b"""[automount]
enabled=false
mountFsTab=false
[interop]
enabled=false
appendWindowsPath=false
[boot]
systemd=false
"""


def build(alpine, opencode, dest):
    for path, digest in ((alpine, ALPINE), (opencode, ARCHIVE)):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("unexpected release archive")
    with tarfile.open(opencode) as archive:
        binary = archive.extractfile("opencode").read()
        if hashlib.sha256(binary).hexdigest() != CLIENT:
            raise ValueError("wrong OpenCode binary")
    with tarfile.open(alpine) as src, tarfile.open(dest, "x") as out:
        for item in src:
            if not item.name.endswith("wsl.conf"):
                out.addfile(item, src.extractfile(item) if item.isfile() else None)
        for name, mode, data in (
            ("etc/wsl.conf", 0o644, CONFIG),
            ("usr/local/bin/opencode", 0o755, binary),
        ):
            entry = tarfile.TarInfo(name)
            entry.mode = mode
            entry.size = len(data)
            out.addfile(entry, io.BytesIO(data))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
