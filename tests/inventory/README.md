# Test inventory

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Level 0 compares current discovery with [manifest.csv](manifest.csv). Register each Python module and unittest ID, Node module and TAP title, or Cargo target and exact libtest name. List ignored and optional Rust tests too. Run the required higher levels separately using the [stand guide](../stand/README.md).

For a standalone check on Windows, configure the native build environment, Python 3.12 and Node.js 20+. Run from the repository root with a fresh sibling directory for each build. Supply the current Cargo JSONL with `--rust`. Omit `--run-rust` only to inspect the lists without running the Rust tests.

First complete the [Windows release build](../../docs/development.md) with the default output directory.

~~~powershell
$bin = (Resolve-Path target/dist/bin).Path
$env:QWENSTEIN_GGML_LIB_DIR = $bin
$env:QWENSTEIN_ENGINE_LIB_DIR = $bin
$env:PATH = "$bin;$env:PATH"
python -I -B tests/inventory/check.py --offline ../proof/offline
cargo test --locked --release --features runtime --all-targets --no-run --message-format=json-render-diagnostics > ../proof/build.jsonl
python -I -B tests/inventory/check.py --rust ../proof/rust --build ../proof/build.jsonl --run-rust
~~~

The [selector list](../selectors/cases.json) records test names and levels. Private input paths and launch plans belong to the separate hardware harness.
