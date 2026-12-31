# A request through Qwenstein

[English](architecture.md) · [Русский](architecture_RU.md) · [Srpski](architecture_SR.md)

1. The single-user [HTTP server](../src/server/server.rs) on Windows accepts loopback requests. [Protocol code](../src/protocol) renders messages and tools into the model prompt. Capacity includes template, control tokens and output. Keep reasoning, tool arguments and visible text separate when streaming.
2. The [cache](../src/cache) matches token prefixes. Restore only compatible state and process the remaining IDs in [prefill](../native/cuda/src/prefill.cu). Keep the committed position consistent with KV, the sparse index, recurrent state and PLE history across retries and restores.
3. [Generation](../src/engine/generation.rs) drives the CUDA [forward pass](../native/cuda/src/forward.cu). Each of ten groups contains three GDN blocks followed by QSA. Block 1 (zero-based) also uses PLE. The FP32 router selects experts independently of [placement](../src/engine/adapt.rs). CPU and GPU execute their shares alongside the shared expert.

Keep mapped weights alive while native pointers reference them. Fence CUDA before reusing slots or publishing migrated weights. On failure restore a consistent checkpoint or replay from verified IDs. Never publish a partial prefix as committed.

## Retrying a cancelled request

A greedy request interrupted after streaming starts can reuse its prompt on the next request. This also applies when the server detects a disconnect on the final checked write. With RAM checkpoints enabled, the server can retain the prompt point, its first prediction and existing intermediate chunk points if at least 1,024 IDs follow the last reusable boundary. It rolls back to the previous committed state. It never commits the interrupted answer.

The next request must have the same token IDs, template cuts and session owner, including an absent owner. The server processes requests sequentially. The points depend on resident KV and index history and expire before another request can overwrite it. They are charged to the RAM budget and can be discarded under pressure. An edit, an incompatible mode or a missing point follows normal prefix matching without the saved prediction. After a successful retry, a later edit can reuse retained chunks. A repeat of a completed request uses the usual prefix rules.
