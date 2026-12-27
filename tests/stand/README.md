# Stand verification

[English](README.md) · [Русский](README_RU.md) · [Srpski](README_SR.md)

The public checkout lists hardware selectors in [cases.json](../selectors/cases.json). The original numerical captures, GPU traces, fault injection harness and historical control distributions are maintained separately. Running Level 0 does not qualify a GPU. The ignored single-miss latency test assumes six performance cores and 67.507 GB/s of host bandwidth.

The ignored Level 1 gated delta test reads the pinned GGML reference files from the directory specified by `QWENSTEIN_GDN_FIXTURE`. The generator mentioned in the test output is maintained separately.

## 0.1.0 stability

The candidate passed the inference regression and numerical accuracy checks but failed hardware stability testing.

### Earlier stability tests

The earlier candidate failed hardware qualification. For retries after cancellation, we measured time to first token (TTFT) in three pairs of early and late turns per session. The table lists results above the limit. Each percentage is the increase calculated from the median of the three late-to-early ratios.

| Run | Context | TTFT increase | Limit |
|---|---:|---:|---:|
| Candidate, run 4 | 128K | +5.76% | 4% |
| Control, run 1 | 256K | +6.86% | 5% |
| Diagnostic control, run 5 | 256K | +9.93% | 5% |
| Separate earlier run | 128K | +7.01% | 4% |

Control run 3 stopped before inference. Run 5 was diagnostic only and did not replace it. These figures measure changes within each session. They do not establish a regression relative to the control.

In a separate, earlier short test, free GPU memory fell by 37.5 MiB against a 16 MiB limit during background compilation. The cause is unknown. This observation alone does not establish a memory leak.

[HTTP](../http/README.md) · [KLD](../quality/kld/README.md) · [Live](../live/README.md) · [Local build](../../docs/development.md)
