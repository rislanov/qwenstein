# How Qwenstein runs a long conversation

[English](architecture.md) · [Русский](architecture_RU.md) · [Srpski](architecture_SR.md)

A coding agent runs a test and sends back a few lines of output along with the entire conversation. Two costs matter on the next turn. How much of that conversation must the server process again? How much data has to cross the CPU–GPU link for each new token?

Qwenstein serves one local agent on Windows x64. It processes requests in sequence, so one session can keep its working state on the GPU between turns. The design target is Qwen4-35B-A3B with a 256K window on a 12 GB GPU and an AVX2 CPU. This guide follows the current source. See [runtime profiles](running.md) for other memory budgets and experimental configurations.

**A reusable prefix needs matching tokens and model state.** In the [synthetic 256K example](../README.md), the server reused 261,743 tokens and processed 52 new ones. A checkpoint is a saved state at a particular token position. The engine processes everything after the restored position, even matching text beyond the last usable checkpoint. An edit near the start can force a much longer replay.

[Memory](#what-fits-in-memory) · [Request path](#from-a-tool-result-to-the-next-reply) · [CPU and GPU](#why-prompt-processing-and-generation-differ) · [Placement](#how-expert-placement-adapts) · [Recovery](#what-survives-an-interruption)

## What fits in memory

A slot holds the weights of one expert in one layer. The routed experts alone would occupy 19,216 MiB in GPU slots. Only a few participate in each layer for a given token. Qwenstein keeps the original quantized weights available on the host and spends the remaining GPU budget on selected experts.

```mermaid
flowchart TB
    files["Two GGUF files"] --> host
    subgraph ram["Host · RAM"]
        host["Mapped weights and expert arena"]
        points["Prompt checkpoints"]
    end
    subgraph gpu["GPU · VRAM"]
        weights["Dense weights and expert slots"]
        state["Live state and GPU checkpoint"]
    end
    host -->|load weights| weights
    points <-->|save or restore| state
    disk["Disk cache"] <--> points
```

At startup the [CUDA allocator](../native/cuda/src/ctx.cu) budgets for dense weights, history, scratch space, checkpoints and a reserve. The [placement profile](../src/model/placement.rs) fits experts into what remains. Increasing the window can leave fewer slots. If no supported plan fits, startup fails. Native pointers into the [mapped files](../src/model/gguf.rs) and the [host expert arena](../src/engine/arena.rs) must remain valid until all work using them has finished.

### What one token changes

The [forward pass](../native/cuda/src/forward.cu) repeats ten groups of four layers. Three recurrent layers are followed by one sparse attention layer. Each layer also runs a mixture of experts.

| Component | Work per token | What must survive a pause |
|---|---|---|
| [GDN](../native/cuda/src/gdn.cu) · gated recurrent update | Folds new input into a fixed-size summary of earlier tokens. | The active matrices, convolution ring and cursor. Moving a token counter back cannot undo an update. |
| [QSA](../native/cuda/src/qsa_attn.cu) · sparse attention | An index selects up to 512 groups of four positions plus the unfinished tail for attention. | Keys and values (KV), the index and its tail. Selection limits the rows read, while stored history grows with the window. |
| [PLE](../src/model/ple_hash.rs) · per-layer embedding | In the second layer (index 1), the current ID and up to two predecessors select embedding rows for [local context](../native/cuda/src/k_embed.cu). | The preceding IDs and the short convolution history. |
| [MoE](../native/cuda/src/moe_route.cu) · mixture of experts | The FP32 router selects 8 of 256 experts and weights their contributions. A shared expert also contributes. | With adaptation enabled, the demand counters, scores and record of applied and pending swaps. |

At 256K (262,144 positions), KV alone takes **2,720 MiB** (`262144 × 10880` bytes). The index, recurrent state and workspace are additional. See [tensor layouts](kernels.md) for the calculation. This is why sparse attention still needs a memory budget for the full window.

## From a tool result to the next reply

The [Rust server](../src/server/server.rs) accepts loopback HTTP requests. The [protocol layer](../src/protocol) renders messages and tool definitions into a token sequence. The template, control tokens and output all count toward capacity. During streaming the parser separates reasoning, tool arguments and visible text.

```mermaid
flowchart TB
    request["Messages and tools"] --> ids["Render and tokenize"]
    ids --> match{"Compatible checkpoint?"}
    match -->|Yes| restore["Restore prefix"]
    match -->|No| reset["Start at zero"]
    restore -->|Saved prediction| decode
    restore -->|New suffix| prefill["Process remaining IDs"]
    reset --> prefill
    prefill --> decode["Generate and stream"]
    decode -->|Compute error| recover["Restore or replay if possible"]
    decode -->|Completed| commit["Commit turn if caching"]
    decode -->|Disconnected| rollback["Roll back and keep retry point if eligible"]
```

On the ordinary path, `begin` checks [cached prefixes](../src/cache) against the actual IDs and the applicable template and session boundaries. Active GPU state, saved RAM entries and compatible disk entries can supply different starting points. A live checkpoint can refer to KV and index rows already on the GPU. Restoring a parked conversation may also require copying history back. The [disk cache](running.md) checks compatibility with the build, model and memory plan. Cached IDs can reveal prompt text.

The [Rust session](../src/engine/engine.rs) owns the native context. [Generation code](../src/engine/generation.rs) calls CUDA through a [C interface](../src/engine/ffi.rs) to process the suffix and obtain the first prediction. The [chat API](../src/server/chat_wire.rs) accepts only greedy generation. Each [decode step](../src/server/chat_http.rs) picks the highest scoring token and feeds it back until a stop condition or the output limit. An exact retry can skip straight to the saved prediction.

## Why prompt processing and generation differ

**Prefill** processes known input IDs. For a long chunk, many token rows can select the same expert. The [batch scheduler](../native/cuda/src/moe_sort.cu) groups rows by expert. A resident expert runs on the GPU. If its weights are missing from VRAM, the default batch path uses the CPU for up to 16 rows **per expert in that chunk**. Above that threshold it brings the weights to the GPU and spreads the transfer cost across the rows. [Short suffixes](../src/engine/generation.rs) of fewer than 64 IDs skip batching.

Batch prefill can [borrow space](../native/cuda/src/weights.cu) from the expert pool. Its temporary slot table excludes displaced weights. Before decode resumes, the engine restores affected weights and the original table. A cache hit with a long suffix can therefore still incur transfers. The 52-token example takes the short path.

**Decode** needs the previous prediction to produce the next token. A single row offers little opportunity to amortize a weight upload. The GPU handles resident experts. A selected expert outside VRAM normally runs on the CPU, with one exception for displaced weights described below. The GPU sends a compact job through shared mapped memory. This diagram shows possible overlap. Arrow spacing has no timing significance.

```mermaid
sequenceDiagram
    participant G as GPU
    participant J as Shared job
    participant C as CPU workers
    G->>J: Expert IDs, scores, input
    G->>J: Signal job number
    par Local work
        G->>G: GPU experts
    and Host work
        C->>J: Read job
        C->>C: CPU experts
        C->>J: Results and done flag
    end
    J-->>G: Matching job number
    G->>G: Merge contributions
```

The [CUDA handshake](../native/cuda/src/doorbell.cu) makes the payload visible before publishing the job number. The [AVX2 workers](../src/cpu/cpu_pool.rs) return the matching completion number. Before the [merge](../native/cuda/src/moe_shared.cu), the GPU waits only for the part of the CPU job that did not overlap its own work. A timeout is an error. A late worker must finish before the buffer is reused.

## How expert placement adapts

Routing chooses **which experts** the model uses. Placement chooses **which weights** occupy VRAM. The scheduler chooses **where to compute** each contribution. These decisions can differ even for the same expert.

```mermaid
flowchart TB
    counts["Count selections over four decode tokens"] --> rank["Update demand scores"]
    rank --> test{"Eligible replacement?"}
    test -->|No| keep["Keep current slots"]
    test -->|Yes| copy["Copy into spare slots"]
    copy --> wait["Wait for copies at the boundary"]
    wait --> publish["Activate the new slot table"]
```

With the bundled profile the server automatically tries fitted A2, the adaptive policy shown here, for 4K through 256K and the experimental 512K window. [`--adapt 0`](running.md) forces static placement.

[Each A2 round](../src/engine/adapt.rs) covers four decode tokens and discounts older counts. A candidate must be used in two consecutive rounds and outscore the resident it would replace by more than 0.5. At most eight swaps per round are scheduled across the model, subject to compatible spare slots. The old table remains usable during the copy. [CUDA events](../native/cuda/src/weights.cu) order publication and protect slots from early reuse.

Moving an expert should not change the answer. Floating-point sums depend on the order of addition, and the CPU and GPU kernels can round differently. [Fitted A2](../src/engine/generation.rs) therefore keeps two separate records.

- **The reference plan** is set at startup, when the profile is fitted to the GPU budget and before spare slots are set aside. It assigns each expert to the CPU sum or the GPU sum and does not change during the session.
- **The current slots** show which weights are in VRAM now. Swaps change only this record. In this mode only decode drives them.

Consider a [single-token decode step](../native/cuda/src/moe.cuh) (`k == 1`). Suppose an expert from the CPU sum has moved into VRAM. The GPU computes it with a [kernel that follows the CPU arithmetic](../native/cuda/src/moe_hits.cu), and the result still goes into the CPU sum. In the opposite case an expert from the GPU sum loses its slot. The GPU then reads its weights through mapped host memory. The [merge code](../native/cuda/src/moe_shared.cu) adds the two sums in the same order every time. This covers swaps within a session. A different startup plan can still change the output.

In the [swap-cap pilot](experiments/README.md), fewer misses coincided with slower decode in one pair. Miss counts alone cannot establish a speedup.

<a id="retrying-a-cancelled-request"></a>

## What survives an interruption

Streaming a token and committing a conversation are separate events. With caching enabled, `finish` publishes a completed turn. A disconnect can leave the client with visible text while the server returns to the previous committed state. The interrupted answer never becomes part of the next prompt automatically. The retry shortcut below is available in current source builds and absent from the 0.1.0 ZIP releases.

| Event | What the next request can reuse |
|---|---|
| Completed turn or an edited prompt | Ordinary prefix matching. An edit can reuse an earlier compatible chunk checkpoint. |
| Disconnect after streaming begins or detected on the final checked write | With RAM checkpoints, greedy decoding may retain the prompt endpoint, its first prediction and existing intermediate chunk points. With fewer than 1,024 IDs after the last reusable boundary or with RAM checkpoints off, this shortcut is unavailable. |
| Immediate exact retry | All prompt IDs, template cuts and the session owner must match, including the absence of an owner. If the retained state is compatible, decode starts with the saved prediction. After a successful retry, later edits can reuse retained chunk points. |
| Different request, incompatible mode or eviction | Retry points count against the RAM limit and depend on resident KV and index history. They expire before another request can overwrite that history. Normal prefix lookup proceeds without the saved prediction. |

A disconnect detected before the first stream event on the original request creates no retry point. The next lookup consumes a retained point even on a mismatch. If an exact retry is itself interrupted, the server can retain a new point under the same eligibility checks.

The [retry code](../src/cache/prompt_cache_ram.rs) keeps this temporary state separate from the committed turn. On a computation failure the engine can [restore a checkpoint](../native/cuda/src/checkpoint.cu) or [replay verified IDs](../src/engine/generation.rs). The token position, KV and index history, GDN and PLE state, and adaptive placement must agree before execution resumes. If recovery fails, the incomplete prefix cannot be published.

## Where to check a change

| Change | Evidence to inspect |
|---|---|
| Prompt formatting or streaming | [Protocol tests](../src/protocol/tests.rs) and [checked HTTP writes](../src/server/chat_http.rs) |
| Routing, precision or placement | [MoE comparisons](../src/engine/tests/c5_tests.rs) and [numerical tolerances](numerics.md) |
| Worker handoff or memory reuse | [CPU job tests](../src/engine/tests/c6_tests.rs) and [rollback tests](../src/engine/tests/c7_tests.rs) |
| Prefix matching or cancellation | [Retry and fault tests](../src/engine/tests/cancel_replay.rs) and [disk cache tests](../src/cache/prompt_cache_disk_tests.rs) |

See [test selection](../tests/README.md) for hardware requirements and [measurements](../bench/README.md) for performance comparisons.
