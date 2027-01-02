# Working on Qwenstein

Qwenstein runs a local inference server for one coding agent on Windows x64 with AVX2 and NVIDIA Ada.
Read [CONTRIBUTING.md](CONTRIBUTING.md) before editing. Write code, comments and PRs in English.

## Scope and correctness

- Check the issue and approval requirements in CONTRIBUTING before starting work.
- Keep each change focused. Reuse existing code and dependencies where practical.
- Preserve weight precision, routing, tokenizer behavior, tool calls and committed context.
- Keep CUDA synchronization, rollback and validation intact. Respect [numerical tolerances](docs/numerics.md).
- Agree on reference changes separately before updating hashes.

## Privacy

- Keep models, private prompts, credentials, raw logs and traces out of Git.
- Use placeholders for personal information, local usernames, hostnames, machine IDs and local paths. Include only hardware details needed to reproduce results.
- Before committing, review `git diff --cached` for private data.

## Workflow

- Find the root cause before fixing a bug. Write a regression test first when you can run it.
- Register new or renamed tests in [the inventory](tests/inventory/README.md) via `tests/inventory/manifest.csv`.
- Keep Level 1–3 names and levels in `tests/selectors/cases.json` in sync with the manifest. Update `inputs.lock.json` only when the pinned inputs change.
- Keep English, Russian and Serbian READMEs and guides in sync. Flag missing translations in the PR.
- When behavior or ownership changes, [update the architecture guide and diagrams](CONTRIBUTING.md#maintaining-the-architecture-guide) in the same PR.
- If a PR or optimization produces new measurements for a metric in the main README, update the figures, conclusions and links to results in all three languages in the same PR. If the runs are not comparable, keep the existing figures and explain the differences in the PR.
- Keep generated plans and agent notes out of commits. Disclose substantial AI assistance in the PR.

## Recording research

- Check the public issue and [experiment index](docs/experiments/README.md) for prior trials. Follow [Recording an experiment](CONTRIBUTING.md#recording-an-experiment) for each variant. Reuse existing criteria or record them before testing the candidate.
- Append the result to the issue even if the trial stops early or produces no PR. Keep a failed trial separate from the broader research question.
- Describe the technical decision and its rationale without naming the decision maker, quoting people, linking to their statements or recounting internal discussions. Mark an unresolved decision as pending. Never turn a recommendation into a decision.
- Publish only authorized, sanitized material. Otherwise return a publication-ready draft marked **unpublished** in the handoff. A draft does not replace required approval.

## Verification

Run the [offline checks](tests/README.md) from the repository root with Python 3.12, Node.js 20+ and Git.
Choose a fresh output directory for each run.

```sh
python -I -B scripts/check-fixtures.py
python -I -B tests/links/check_links.py
python -I -B tests/inventory/check.py --offline ../offline
```

Report actual results and explain skipped checks. Offline checks cover only part of Level 0.
Level 0 does not validate GPU behavior. Back speed claims with [before-and-after measurements](bench/README.md).
