# Contributing to Qwenstein

[English](CONTRIBUTING.md) · [Русский](CONTRIBUTING_RU.md) · [Srpski](CONTRIBUTING_SR.md)

Qwenstein serves one local coding agent on Windows x64 with AVX2 and NVIDIA Ada. Start with the [architecture](docs/architecture.md) and the [build guide](docs/development.md).

## What to contribute

You can open a pull request (PR) directly for a focused bug fix, a reproducer, a test, documentation or a translation. Compatibility reports are welcome as issues.

Open an issue before refactoring. For performance work or changes to CUDA kernels, numerical references, defaults, supported hardware or architecture, **open an issue and get maintainer approval before you start**. This also applies to bug fixes in those areas. For optimizations, describe the bottleneck, proposed change and how you will verify both speed and correctness.

## Reporting a bug

Include the commit or release, OS, CPU, GPU, driver version and steps to reproduce the problem. Describe what you expected and what happened. Share only the relevant command and error output. Remove credentials, private prompts and local paths before posting.

## Contributing without a GPU

Run the [offline checks](tests/README.md) from a clean checkout with Python 3.12, Node.js 20+ and Git. These checks cover part of Level 0. For non-draft PRs targeting `main`, CI runs Level 0 on Linux with CUDA stubs. It skips Windows-only tests.

You can submit a PR without running hardware tests. Report the results of the checks you ran and explain why you skipped any others. If hardware validation is required, the PR may remain open until a maintainer can verify the change.

## Before opening a pull request

- Keep the PR focused on one problem. Explain the change and include a reproducer or test for bug fixes. Write code, comments and PRs in English.
- Register new or renamed tests in [`tests/inventory/manifest.csv`](tests/inventory/manifest.csv), including ignored Rust tests. For Levels 1–3, record the same names and levels in [`tests/selectors/cases.json`](tests/selectors/cases.json). Update `inputs.lock.json` only when the pinned inputs change. See the [test inventory](tests/inventory/README.md).
- Update the English, Russian and Serbian versions of each affected README or guide together. Mention any translations you need help with in the PR.
- Preserve weight precision, routing, tokenizer behavior, tool calls and committed context. Follow the [numerical tolerances](docs/numerics.md). Agree on reference changes separately before updating hashes.
- Back performance claims with before-and-after [measurements](bench/README.md). Report hardware, build, model, context, cache state, output checks, run count and failures. Optimizations must preserve model quality and behavior.
- If a PR or optimization produces new measurements for a metric in the main README, update the figures, conclusions and links to results in all three languages in the same PR. If the runs are not comparable, keep the existing figures and explain the differences in the PR.
- Record upstream revisions and license notices in [THIRD_PARTY](THIRD_PARTY.md).

## Privacy

Keep model files, private prompts, credentials, raw logs and traces out of Git. Replace personal information, local usernames, hostnames, machine IDs and local paths with placeholders. Include only hardware details needed to reproduce results. Before committing, review `git diff --cached` for private data.

## AI-assisted changes

AI tools are welcome. If they contributed substantially, name them in the PR and describe what they helped with. You are responsible for every change you submit. Review it and be ready to explain it. Report only tests and benchmarks you actually ran. Keep generated plans and agent notes out of the PR.
