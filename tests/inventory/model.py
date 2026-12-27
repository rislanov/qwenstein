"""Bind the Level 0 inventory to one verified Windows distribution."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tests/regression")]
from check import exact
from validate import CORE, TESTS, read, require, verify_build

REQUIRED = CORE | {TESTS, "cudart64_13.dll"}


def runtime_paths(rows):
    binaries = {Path(row["path"]): row["sha256"] for row in rows}
    if (len(binaries) != len(rows) or len({p.parent for p in binaries}) != 1
            or not REQUIRED <= {p.name.lower() for p in binaries}):
        raise ValueError("Incomplete or duplicate runtime registration")
    return binaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-bin", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    harness = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = read(args.build)
    files = verify_build(manifest, args.sha, ROOT / "profiles/default.qprof")
    product = manifest.get("product_source_sha", args.sha)
    require(product == args.sha, "Test and product source binding differs")
    runtime_paths(list(files.values()))
    exe = Path(files[TESTS]["path"])
    exact(sorted(files), [p.name.lower() for p in exe.parent.iterdir()
                          if p.suffix.lower() in {".exe", ".dll"}])

    if args.verify_bin.resolve() != exe.parent.resolve() or args.sha != harness:
        raise ValueError("Native build directory or checkout differs from registration")


if __name__ == "__main__":
    main()
