# Experiment index

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

## Research findings

Each row links to the issue or pull request that records the trial. Dates refer to the entries in the [research log](../../CONTRIBUTING.md#recording-an-experiment). A is the baseline and B is the candidate.

| Recorded | Variant | Finding and next step |
|---|---|---|
| 2027-01-01 | [Exact retry after a disconnect (#62)](https://github.com/rislanov/qwenstein/pull/62) | Adopted in current source. The median time to the first visible text of a retry fell from 45.091 to 0.047 s at 128K and from 92.329 to 0.052 s at 256K. Six alternating pairs per depth, all with matching output. This covers only an identical request after a disconnect during streaming. In a separate tool workload at 128K, 12 pairs do not rule out a 2% increase in total time. Next, test retries after a completed response in [#46](https://github.com/rislanov/qwenstein/issues/46). |
| 2026-12-30 | [CPU prefetch at 128K (#48)](https://github.com/rislanov/qwenstein/issues/48) | *Retrospective.* Median decode rose from 60.608 to 62.522 tok/s, but elapsed time increased by 0.2% in AB and fell by 6.2% in BA. The pilot required a gain above 1% in both orders. No decision is recorded. Next, estimate how much CPU wait could be eliminated. |
| 2026-12-30 | [A2 swap cap at 256K (#47)](https://github.com/rislanov/qwenstein/issues/47) | *Retrospective.* With the cap raised from 8 to 16, CPU misses fell by 17% and decode fell from 65.597 to 64.710 tok/s in a single BA pair. The effect of run order is unknown. The cap stayed at 8. Compare both orders before drawing a speed conclusion. |

## Pre-release measurements on an RTX 4070 Ti

These results describe the workloads listed below. In these tests, `fitted A2` means adaptive expert placement using the bundled profile, adjusted to fit the available GPU memory.

| Hypothesis and workload | Comparison | Outcome |
|---|---|---|
| Fitted A2 should accelerate decode. Fixed 128K tape, static → A2 | 62.03 → 75.38 tok/s | Default when memory permits. |
| Prefix reuse should shorten turn two without a session header. 128K HTTP, first meaningful SSE event, before → after | 49.518 → 0.205 s | Accepted. |
| MTP drafts should beat single-token decode on C1′ | 1.037× < 1.10× | Closed. |
| History lookup should accelerate repeated text. Fixture / task set on 3,514 slots. Full profile failed the VRAM reserve. | 1.006× / 0.930× | Closed. |
| Extra passes should improve quality. RustingStrata 4K greedy T1/T2/T3, HumanEval and C1′ | 75/80 → 74/80 → 74/80 · 102/112 → 105/112 → 100/112 · HumanEval 54.924/40.275/31.523 tok/s | Closed. |
| Publishing A2 after 2 instead of 4 tokens should save 3%. Paired 2,048 steps at 128K / 256K | B/A 0.99922 / 0.99539 · Δ argmax 107 / 111 | Rejected. |
| On-demand loading should cut warm prefill. 128K +103 IDs, off → on. 4K +19 IDs, before migrations | 0.701 → 0.549 s · 4K +4.91% > 2% | Opt-in only. |
| Does Qwenstein reduce total HTTP time? OpenCode replay medians, three runs. Qwenstein, Strata, RustingStrata, llama.cpp in order | 33.06 · 35.31 · 43.52 · 58.92 s | Lowest total, Strata faster to first post-tool fragment. |
| Could eliminating prefill meet the OpenCode target? Seven short post-tool turns | 289 ms < 301 ms | Estimated upper bound. |

[Historical measurements](../../bench/README.md)
