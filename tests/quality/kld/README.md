# Full KLD

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Rebuild all 45,056 tokens using Python 3.12, `tiktoken==0.11.0`, llama.cpp at `aa16847d7c49c1094d076dc8e1cdd2413b485a98` and a directory with `tokenization_qwen4.py` and `tiktoken.model` from the [lock](../../../inputs.lock.json). The script verifies both hashes and compares the resulting bytes.

~~~sh
python -I -B tests/quality/kld/rebuild.py --llama LLAMA_DIR --oracle ORACLE_DIR
~~~

The [recipe](rebuild.py) takes 4,096 tokens per source file (CRLF), rotates four chat fixtures and takes 1,024 tokens per original text (LF). Mixed sequences concatenate slices of code and chat. Scoring skips 64 tokens per sequence. Quick scores 5,952 positions and Full scores 43,776.

[Prepare CPU references](../../../docs/restore.md)

Run `preflight`, `run` and `audit` in order for each build on the same machine. Use a fresh output directory for each `run` and reuse it for that build’s `audit`. Substitute the build’s manifest, its SHA-256 and the full source commit SHA (`FULL_SHA`) in the templates below.

1. **Control.** Set `CONTROL_SHA` to the independent control revision. Use that same SHA for `FULL_SHA` and add `--record-control` to all three commands.
2. **Review.** Before measuring the candidate, verify the control revision, inputs and metrics. On the reference system, compare mean, p99 and top-1 with the full-precision `baseline` in [thresholds.json](thresholds.json). Investigate differences before approving the SHA-256 of the control’s `receipt.json`. The script applies tolerances to the baseline.
3. **Candidate.** Keep `CONTROL_SHA` fixed. Use the candidate’s distinct `FULL_SHA` and replace `--record-control` with `--control REF_DIR/receipt.json --control-sha256 APPROVED_HASH` in all three commands. Keep the control evidence beside its receipt.

The script uses the control revision and receipt hash you supply. It requires an exact match between candidate and control for position count, mean, p99, p999 and top-1.

~~~text
python -I -B tests/quality/kld/full_kld.py preflight --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA
python -I -B tests/quality/kld/full_kld.py run --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA --out NEW_DIR --timeout-s SECONDS
python -I -B tests/quality/kld/full_kld.py audit --inputs-root RESTORED --build-manifest BUILD --build-sha256 BUILD_HASH --source-sha FULL_SHA --control-source CONTROL_SHA --out NEW_DIR
~~~

## Calibration on the reference system

| 4K | Mean KLD | p99 | p999 | Top-1 |
|---|---:|---:|---:|---:|
| [llama.cpp N0](n0.json) | 0.06955378 | 1.40328826 | 4.24590695 | 0.93784265 |
| Qwenstein Quick | 0.05626396 | 1.10772081 | 3.60411519 | 0.94052419 |
| [Qwenstein Full](thresholds.json) | 0.06580164 | 1.26188537 | 4.16425219 | 0.94113213 |
