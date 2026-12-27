# A request through Qwenstein

[English](architecture.md) · [Русский](architecture_RU.md) · [Srpski](architecture_SR.md)

1. The single-user [HTTP server](../src/server/server.rs) on Windows accepts loopback requests. [Protocol code](../src/protocol) renders messages and tools into the model prompt. Capacity includes template, control tokens and output. Keep reasoning, tool arguments and visible text separate when streaming.
2. The [cache](../src/cache) matches token prefixes. Restore only compatible state and process the remaining IDs in [prefill](../native/cuda/src/prefill.cu). Keep the committed position consistent with KV, the sparse index, recurrent state and PLE history across retries and restores.
3. [Generation](../src/engine/generation.rs) drives the CUDA [forward pass](../native/cuda/src/forward.cu). Each of ten groups contains three GDN blocks followed by QSA. Block 1 (zero-based) also uses PLE. The FP32 router selects experts independently of [placement](../src/engine/adapt.rs). CPU and GPU execute their shares alongside the shared expert.

Keep mapped weights alive while native pointers reference them. Fence CUDA before reusing slots or publishing migrated weights. On failure restore a consistent checkpoint or replay from verified IDs. Never publish a partial prefix as committed.
