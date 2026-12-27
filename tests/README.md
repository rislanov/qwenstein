# Test selection

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Run these checks from the repository root with Python 3.12, Node.js 20+ and Git. They need no model, CUDA or network. Choose a fresh output directory.

```sh
python -I -B scripts/check-fixtures.py
python -I -B tests/links/check_links.py
python -I -B tests/inventory/check.py --offline ../offline
```

These checks cover fixtures, links and the Python and Node suites. Full Level 0 also runs Rust tests on a clean build. Use the [Windows source build](../docs/development.md) or the Linux CI workflow.

| Level | Checks |
| --- | --- |
| 0 | Rust, Python and Node tests, formatting, lint, links and file hashes. [GitHub Actions](../.github/workflows/level-0.yml) runs Linux Level 0 on non-draft PRs targeting `main` when opened, reopened, updated or marked ready for review. It also supports manual runs. |
| 1 | Weights, tensor layout and tokenizer. Requires the historical numerical references. |
| 2 | CUDA operations against scalar, trace and GGML references. Requires the historical references and projector. |
| 3 | Fault recovery, RAM, disk, HTTP, SSE, Live and host counters. Requires the maintainer stand and separate test inputs. |

Only Level 0 runs through `scripts/test.ps1` here. Levels 1–3 remain registered so that discovery also checks ignored tests.

[Hardware checks](stand/README.md) · [Reference inputs](../docs/restore.md)

[Inventory](inventory/README.md) · [HTTP](http/README.md) · [Live](live/README.md) · [KLD](quality/kld/README.md) · [C1′](quality/c1/README.md) · [Performance](performance/README.md)

## Test names

- **C1′** — Paired checks of tool calls and responses on a panel of tasks.
- **G9** — A three-turn HTTP test with two tool calls in a 128K context.
- **N0** — The llama.cpp baseline for comparing output distributions.
- **M21** — Replay of captured token IDs to check deterministic adaptive placement.
- **Tier B** — Limits on divergence and token agreement with CPU references.
- **[`c6_tests.rs`](../src/engine/tests/c6_tests.rs)** — CPU–GPU job handoff, timeout and worker failure tests.
