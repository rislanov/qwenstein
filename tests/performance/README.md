# Paired performance checks

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

Use the [native 4K check](../../bench/README.md) for a local build. The analysis below accepts pairs from an external collector.

The synthetic `fixed` tests repeat the corpus prefix to fill the context. They use the final 2,048 token IDs from the corpus for decode. Those IDs also occur in the prefix. Register a new A/A series for the new inputs and SSE client. The collector compares the tape and output hashes across arms.

Use a separate register for each execution mode, protocol and client. The external collector must retain every raw attempt including failures. Build digests identify the complete measured build manifest. Keep telemetry off and measure outside the regression GPU window.

```sh
python -B -m unittest discover -s tests/performance
python -B tests/performance/paired.py aa.json draft.json --reference REF_SHA256
```

Follow the synthetic schema in [test_paired.py](test_paired.py). Each workload holds chronological pairs of runs with unique IDs. Register the pair count before collection. At 4096, 65536, 131072 and 262144 occupied tokens (actual prompt plus committed output, with the output length fixed before measurement), measure committed decode and cold prefill in fixed, warm first engine ID and first visible content from request start plus verified task time in sse, and externally sampled peak RAM and VRAM in memory. Keep setup identical across arms, repetitions and comparisons within each workload.

Use quick-4096 only for Quick elapsed time. Record capacity 4096, maximum observed prompt length and 5952 scored positions in output_tokens. The input and output digests bind the corpus and position results.

The draft has no verdict. Independently review the raw controls before collecting candidate data. Freeze at least three pairs per workload and fractional loss limits per metric. Each limit must exceed observed A/A spread, the maximum of both within-pair ratios minus one.

Keep the draft, samples, machine name, GPU UUID and full baseline private. Commit only the registration in a separate `baseline.json` commit. Include exactly `draft_sha256` over the original draft bytes, `review` with a public `reason` and per-workload `series` containing `pairs` and `limits`, and `baseline_sha256` over the full file. Pin the registration file's SHA-256 externally as `REGISTRATION_SHA256`.

The command replaces the draft's null review and writes a new private file as compact, sorted, ASCII-escaped JSON with a single trailing LF. In the collector configuration set `baseline` to this file and `baseline_sha256` to its **full file hash** (`FULL_SHA256`) from the registration.

```sh
python -I -B tests/performance/materialize.py PRIVATE_DRAFT baseline.json PRIVATE_FULL --sha256 REGISTRATION_SHA256
python -B tests/performance/paired.py ab.json report.json --candidate NEW_SHA256 --baseline PRIVATE_FULL --baseline-sha256 FULL_SHA256
```

Alternate AB then BA. Each pair contributes B/A regardless of order. The median ratio must stay above or at one minus the limit for throughput and below or at one plus the limit for latency and memory. A passing median within A/A noise of the boundary or a breach in either order alone is inconclusive. Report order and noise warnings separately. The median determines acceptance. Never add repetitions to obtain a pass.

For SSE at every depth, each paired arm starts three fresh servers and repeats the same cold warmup and verified warm request. Run the three launches for each arm consecutively in `AAA BBB` or `BBB AAA` order. Use the same three-launch arms for A/A. Keep the raw launches under `repeat-1` through `repeat-3` in each arm folder. The arm's `sample.json` contains the median of each timing metric, with setup and output IDs verified across all three launches. Apply the existing paired gates to these arm medians. Fixed, memory, Quick and diagnostic smoke use one launch per arm. Three complete pairs use 126 launches.
