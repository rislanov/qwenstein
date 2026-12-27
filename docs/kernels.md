# Tensor and state layouts

[English](kernels.md) · [Русский](kernels_RU.md) · [Srpski](kernels_SR.md)

[GGUF dimensions](../src/model/plan.rs) start with the contiguous axis. Gate and up use `[2048, 512, 256]`, down uses `[512, 2048, 256]`. The last axis selects the expert. Keep source blocks intact across CPU/GPU placement.

| Layer (0–39) | Gate, up | Down |
| --- | --- | --- |
| 0–7 | IQ4_XS | Q5_K |
| 8–31 | Q4_K | Q5_K |
| 32–39 | Q5_K | Q6_K |

- [QSA](../native/cuda/src/qsa.cuh) uses 16 query and 2 KV heads of width 256. Each Q8_0 head has eight 34-byte blocks. K and V together across ten layers cost `2 × 10 × 2 × 8 × 34 = 10880` bytes per token before indexing. The FP16 index pools four tokens per group. Up to 512 groups plus a tail of three tokens fit in 2051 rows.
- [GDN](../native/cuda/src/gdn.cuh) stores FP32 recurrent matrices `[30, 32, 128, 128]` and a convolution ring `[30, 3, 8192]`. Preserve the active bank, ring and cursor across chunk boundaries.
- [Embedding](../src/model/plan.rs) · Q5_K `[2048, 248320]` · PLE IQ4_NL `[128, 160003584]` · output Q8_0 `[2048, 248320]`.
