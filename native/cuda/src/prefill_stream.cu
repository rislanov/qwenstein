#include "profile_ranges.hpp"
#include "prefill_stream.cuh"
#include "prefill_trace.hpp"
#include "prefill_layout.hpp"
#include "c2.cuh"
#include "doorbell.cuh"
#include "expert_stream.cuh"
#include "mmq.h"
#include "moe.cuh"
#include "moe_sort.cuh"
#include "qsa_batch.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

namespace {
constexpr int threads = 128;
constexpr int half_ring = prefill_ring_slots / 2;
constexpr int bank_slots = half_ring / 2;
constexpr int max_ring_groups = QW_EXPERTS / bank_slots + 1;

struct HostRouting {
    int32_t counts[QW_EXPERTS], offsets[QW_EXPERTS + 1];
    MoePrefillClass classes[QW_EXPERTS];
    uint32_t error;
    PrefillJobSpec jobs[2];
    int32_t ring_tables[max_ring_groups][QW_EXPERTS];
    int32_t bank_offsets[max_ring_groups + 1][QW_EXPERTS + 1];
};

struct RingSlot {
    uint8_t* weights{};
    cudaEvent_t arrived{}, consumed{};
    int layer{-1}, expert{-1};
    bool in_use{};

    ~RingSlot() {
        if (arrived) cudaEventDestroy(arrived);
        if (consumed) cudaEventDestroy(consumed);
    }
};

int layer_pool(int layer) { return layer < 8 ? 0 : layer < 32 ? 1 : 2; }
int launch_status() { return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA; }

__global__ void activate_experts(const float* gate, float* up, const float* correction, int values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    float g = gate[i];
    float x = up[i];
    if (correction) {
        g = __fadd_rn(g, correction[i]);
        x = __fadd_rn(x, correction[values + i]);
    }
    up[i] = __fmul_rn(__fdiv_rn(g, 1.0f + expf(-g)), x);
}

__global__ void compact_bank(const int32_t* sorted, const int32_t* offsets, const int32_t* bank_offsets,
                             int32_t* rows) {
    const int expert = blockIdx.x;
    const int first = bank_offsets[expert];
    const int count = bank_offsets[expert + 1] - first;
    const int source = offsets[expert];
    for (int i = threadIdx.x; i < count; i += blockDim.x) rows[first + i] = sorted[source + i];
}

__global__ void scatter_bank(const float* bank, const float* correction, const int32_t* offsets,
                              const int32_t* bank_offsets, float* sorted) {
    const int expert = blockIdx.x;
    const int first = bank_offsets[expert];
    const int count = bank_offsets[expert + 1] - first;
    const int destination = offsets[expert];
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < count * width; i += gridDim.y * blockDim.x) {
        const int source = first * width + i;
        const float value = bank[source];
        sorted[destination * width + i] = correction ? __fadd_rn(value, correction[source]) : value;
    }
}

__global__ void merge_experts(const qw_route_observation* routes, const int32_t* rank_to_sorted,
                              const float* output, const float* shared_down, const float* shared_scale,
                              const float* write_gate, float* residual, const QvDev* dev) {
    if (dev->err != QW_OK) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    float sum = 0.0f;
    for (int rank = 0; rank < route_count; ++rank) {
        const int row = rank_to_sorted[col * route_count + rank];
        sum = __fadd_rn(sum, __fmul_rn(routes[col].weight[rank], output[row * width + i]));
    }
    const float projected = __fadd_rn(sum, __fmul_rn(shared_scale[col], shared_down[col * width + i]));
    for (int stream = 0; stream < streams; ++stream) {
        const float scale = 2.0f * sigmoid(write_gate[col * streams + stream]);
        float& value = residual[col * residual_width + stream * width + i];
        value = __fadd_rn(value, __fmul_rn(projected, scale));
    }
}
}

struct QvMoeStream {
    PrefillExpertLease lease;
    std::unique_ptr<PrefillTrace> trace;
    size_t trace_written{};
    HostRouting* host{};
    MoePrefillOrder indexed{};
    qw_route_observation* routes{};
    float* mixed{}, *write_gate{}, *router{}, *gate{}, *up{}, *down{}, *bank_down{}, *correction{}, *low_packed{};
    float* shared_down{}, *shared_scale{};
    int32_t* ring_slots{}, *bank_offsets{}, *bank_rows{};
    PrefillJobSpec* job_spec{};
    void* packed{}, *tiles{};
    size_t ring_begin{}, arena_used{}, io_used{};
    RingSlot ring[3][prefill_ring_slots];
    bool shared_ring{};
    int capacity{}, n{};
    WarmMode warm_mode{};
    int abort_warm_copy{};

    ~QvMoeStream() { if (host) cudaFreeHost(host); }

    // One physical slot owns one event pair, even across layer formats.
    // Fixed pitch keeps both halves disjoint during next-layer prefetch.
    int ring_count() const { return shared_ring ? 1 : 3; }
    RingSlot* ring_for(int pool) { return ring[shared_ring ? 0 : pool]; }
    size_t ring_stride(int pool) const { return qw_slot_bytes(shared_ring ? 2 : pool); }

    bool map(uint8_t* memory, size_t bytes, int rows) {
        capacity = rows;
        static_assert(width == 2048 && streams == 4 && QW_EXPERTS == 256 && route_count == 8 &&
                      expert_hidden == 512 && prefill_ring_slots == 64 && sizeof(int32_t) == 4 &&
                      sizeof(qw_route_observation) == 104 && sizeof(MoePrefillClass) == 1 &&
                      sizeof(PrefillJobSpec) == 2572);
        const int pairs = rows * route_count;
        const size_t strides[] = {qw_slot_bytes(0), qw_slot_bytes(1), qw_slot_bytes(2)};
        const PrefillLayout layout(rows, qw_mmq_packed_bytes(width, pairs),
                                   qw_mmq_tile_bytes(pairs, QW_EXPERTS), strides, shared_ring, true);
        if (layout.arena > bytes) return false;
        auto bind = [&]<typename T>(T*& ptr, size_t offset) {
            ptr = reinterpret_cast<T*>(memory + offset);
        };
        bind(mixed, layout.mixed);
        bind(write_gate, layout.write_gate);
        bind(router, layout.router);
        bind(routes, layout.routes);
        bind(indexed.counts, layout.counts);
        bind(indexed.offsets, layout.offsets);
        bind(indexed.cursors, layout.cursors);
        bind(indexed.sorted_rows, layout.sorted_rows);
        bind(indexed.rank_to_sorted, layout.rank_to_sorted);
        bind(indexed.classes, layout.classes);
        bind(ring_slots, layout.ring_slots);
        bind(bank_offsets, layout.bank_offsets);
        bind(bank_rows, layout.bank_rows);
        bind(up, layout.up);
        bind(down, layout.down);
        bind(bank_down, layout.bank_down);
        // Gate is consumed before the down projection writes this range.
        gate = bank_down;
        bind(correction, layout.correction);
        bind(low_packed, layout.low_packed);
        packed = memory + layout.packed;
        tiles = memory + layout.tiles;
        bind(shared_down, layout.shared_down);
        bind(shared_scale, layout.shared_scale);
        bind(job_spec, layout.job_spec);
        ring_begin = layout.ring_begin;
        for (int pool = 0; pool < ring_count(); ++pool) {
            auto* bank = memory + layout.bank[pool];
            for (int slot = 0; slot < prefill_ring_slots; ++slot)
                ring[pool][slot].weights = bank + ring_stride(pool) * slot;
        }
        arena_used = layout.arena;
        return true;
    }
};

namespace {
int plan_cpu_jobs(HostRouting& host, int layer) {
    host.jobs[0] = {};
    host.jobs[1] = {};
    int job = 0;
    for (int expert = 0; expert < QW_EXPERTS; ++expert) {
        if (host.classes[expert] != MoeCpu || host.counts[expert] == 0) continue;
        const int count = host.counts[expert];
        if (count < 0 || count > 16 || host.offsets[expert] < 0) return QW_EFAILED;
        if (host.jobs[job].n_rows + count > prefill_job_rows && ++job == 2) return QW_EFAILED;
        auto& spec = host.jobs[job];
        const auto group = spec.n_exp++;
        spec.expert[group] = expert;
        spec.source_first[group] = host.offsets[expert];
        spec.n_rows += count;
        spec.first[group + 1] = spec.n_rows;
    }
    if (job) {
        std::fprintf(stderr, "prefill CPU layer=%d split=%u+%u\n", layer, host.jobs[0].n_rows, host.jobs[1].n_rows);
    }
    return QW_OK;
}

int start_cpu_job(qw_ctx& ctx, QvMoeStream& w, int layer, const PrefillJobSpec& host) {
    if (!host.n_rows) return QW_OK;
    if (cudaMemcpyAsync(w.job_spec, &host, sizeof(host), cudaMemcpyHostToDevice, ctx.compute) != cudaSuccess)
        return QW_ECUDA;
    return qw_launch_prefill_job(ctx, w.job_spec, w.indexed.sorted_rows, w.mixed, layer, host.n_rows);
}

int copy_slot(qw_ctx& ctx, RingSlot& slot, int layer, int expert, WorkspaceTrace* trace) {
    if (slot.layer == layer && slot.expert == expert) return QW_OK;
    if (slot.in_use && cudaStreamWaitEvent(ctx.copy, slot.consumed, 0) != cudaSuccess) return QW_ECUDA;
    qw19::Range upload("streamed", layer, expert);
    const int status = qw_copy_prefill_expert(ctx, layer, expert, slot.weights, ctx.copy,
                                              trace ? &trace->streamed : nullptr);
    if (status != QW_OK || cudaEventRecord(slot.arrived, ctx.copy) != cudaSuccess) return QW_ECUDA;
    slot.layer = layer;
    slot.expert = expert;
    slot.in_use = false;
    return QW_OK;
}

int project(qw_ctx& ctx, QvMoeStream& w, int layer, const uint8_t* weights, size_t stride, const int32_t* slots,
            const int32_t* host_slots, int bank) {
    constexpr int gate_types[] = {GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K};
    const int pool = layer_pool(layer);
    const int down_type = pool == 2 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
    const auto stream = ctx.compute;
    auto& offsets = w.host->bank_offsets[bank];
    offsets[0] = 0;
    for (int expert = 0; expert < QW_EXPERTS; ++expert) {
        offsets[expert + 1] = offsets[expert] + (host_slots[expert] >= 0 ? w.host->counts[expert] : 0);
    }
    const int pairs = offsets[QW_EXPERTS];
    if (pairs == 0) return QW_OK;
    qw19::Range projection("project", bank, pairs);
    if (cudaMemcpyAsync(w.bank_offsets, offsets, sizeof(offsets), cudaMemcpyHostToDevice, stream) !=
        cudaSuccess) return QW_ECUDA;
    compact_bank<<<QW_EXPERTS, threads, 0, stream>>>(
        w.indexed.sorted_rows, w.indexed.offsets, w.bank_offsets, w.bank_rows);
    if (launch_status() != QW_OK) return QW_ECUDA;
    const size_t gate_bytes = QW_GATE_BYTES[pool];
    const size_t gate_values = size_t(pairs) * expert_hidden;
    const size_t gate_corrections = 2 * gate_values;
    const size_t correction_values = size_t(w.capacity) * route_count * width;
    // Gate and Up corrections coexist until activation, with the shared low part in the remaining space.
    void* gate_low = qw_mmq_packed_bytes(width, pairs) <= (correction_values - gate_corrections) * sizeof(float)
        ? w.correction + gate_corrections : nullptr;
    const size_t room = size_t(w.capacity) * width * sizeof(float);
    void* down_low = ctx.config.capacity <= 4096 && qw_mmq_packed_bytes(expert_hidden, pairs) <= room
        ? w.low_packed : nullptr;
    const auto run = [&](int kind, size_t offset, const int32_t* rows, const float* input,
                         float* output, int m, int k, void* low_packed, float* correction, bool reuse_pack) {
        qw19::Range mat(offset == 0 ? "gate" : reuse_pack ? "up" : "down", m, k);
        return qw_mmq_ids_q8k(kind, weights + offset, stride, slots, rows, w.bank_offsets, input,
                                w.packed, low_packed, w.tiles, output, correction, m, pairs, k,
                                QW_EXPERTS, ctx.dev, stream, reuse_pack);
    };
    int status = run(gate_types[pool], 0, w.bank_rows, w.mixed, w.gate, expert_hidden, width,
                     gate_low, w.correction, false);
    if (status == QW_OK) {
        status = run(gate_types[pool], gate_bytes, w.bank_rows, w.mixed, w.up, expert_hidden, width,
                     gate_low, w.correction + gate_values, true);
    }
    if (status != QW_OK) return status;
    const int values = pairs * expert_hidden;
    qw19::Range act("activate");
    activate_experts<<<(values + threads - 1) / threads, threads, 0, stream>>>(
        w.gate, w.up, pool == 0 ? nullptr : w.correction, values);
    if (launch_status() != QW_OK) return QW_ECUDA;
    act.close();
    status = run(down_type, 2 * gate_bytes, nullptr, w.up, w.bank_down, width, expert_hidden,
                 down_low, w.correction, false);
    if (status != QW_OK) return status;
    qw19::Range scatter("scatter");
    scatter_bank<<<dim3(QW_EXPERTS, 16), threads, 0, stream>>>(
        w.bank_down, down_type == GGML_TYPE_Q5_K ? w.correction : nullptr, w.indexed.offsets, w.bank_offsets, w.down);
    return launch_status();
}

int project_ring(qw_ctx& ctx, QvMoeStream& w, int layer, int batch, const int* slots, int n) {
    const int pool = layer_pool(layer);
    auto* ring = w.ring_for(pool);
    qw19::Range arrivals("arrivals", batch, n);
    auto& table = w.host->ring_tables[batch];
    std::fill_n(table, QW_EXPERTS, -1);
    for (int i = 0; i < n; ++i) {
        auto& slot = ring[slots[i]];
        table[slot.expert] = slots[i];
        if (cudaStreamWaitEvent(ctx.compute, slot.arrived, 0) != cudaSuccess) return QW_ECUDA;
    }
    if (cudaMemcpyAsync(w.ring_slots, table, sizeof(table), cudaMemcpyHostToDevice, ctx.compute) !=
        cudaSuccess) return QW_ECUDA;
    arrivals.close();
    const int status = project(ctx, w, layer, ring[0].weights, w.ring_stride(pool),
                               w.ring_slots, table, batch + 1);
    if (status != QW_OK) return status;
    for (int i = 0; i < n; ++i) {
        auto& slot = ring[slots[i]];
        if (cudaEventRecord(slot.consumed, ctx.compute) != cudaSuccess) return QW_ECUDA;
        slot.in_use = true;
    }
    return QW_OK;
}

int streamed(qw_ctx& ctx, QvMoeStream& w, int layer) {
    const int begin = layer % 2 * half_ring;
    auto* ring = w.ring_for(layer_pool(layer));
    std::array<bool, QW_EXPERTS> assigned{};
    int slots[bank_slots], n = 0, batch = 0;
    for (int i = begin; i < begin + bank_slots; ++i) {
        const auto& slot = ring[i];
        if (slot.layer != layer || w.host->classes[slot.expert] != MoeStream) continue;
        slots[n++] = i;
        assigned[slot.expert] = true;
        if (w.trace) {
            auto& action = w.trace->layers[layer].actions[slot.expert];
            // A ring hit consumes a previously counted prefetch. Reject unexpected reuse.
            action = action == 'p' ? 'h' : '!';
        }
    }
    if (n) {
        const int status = project_ring(ctx, w, layer, batch++, slots, n);
        if (status != QW_OK) return status;
    }

    n = 0;
    for (int expert = 0; expert < QW_EXPERTS; ++expert) {
        if (assigned[expert] || w.host->classes[expert] != MoeStream) continue;
        const int index = begin + (batch % 2) * bank_slots + n;
        if (w.trace) {
            const auto& slot = ring[index];
            auto& action = w.trace->layers[layer].actions[expert];
            const bool hit = slot.layer == layer && slot.expert == expert;
            action = action == '-' && !hit ? 'd' : '!';
        }
        const int status = copy_slot(ctx, ring[index], layer, expert, w.lease.trace);
        if (status != QW_OK) return status;
        slots[n++] = index;
        if (n == bank_slots) {
            const int projected = project_ring(ctx, w, layer, batch++, slots, n);
            if (projected != QW_OK) return projected;
            n = 0;
        }
    }
    return n == 0 ? QW_OK : project_ring(ctx, w, layer, batch, slots, n);
}

}

int qw_prefill_stream_prepare(qw_ctx& ctx) {
    auto stream = std::unique_ptr<QvMoeStream>(new (std::nothrow) QvMoeStream{});
    if (!stream) return QW_ENOMEM;
    if (ctx.config.flags & QW_FLAG_PREFILL_TRACE) {
        static_assert(QW_LAYERS == 40 && QW_EXPERTS == 256);
        stream->trace.reset(new (std::nothrow) PrefillTrace{});
        if (!stream->trace) return QW_ENOMEM;
    }
    stream->shared_ring = qw_shared_prefill_ring(ctx.config);
    if (cudaHostAlloc(&stream->host, sizeof(HostRouting), cudaHostAllocDefault) != cudaSuccess) return QW_ENOMEM;
    for (int pool = 0; pool < stream->ring_count(); ++pool) {
        for (auto& slot : stream->ring[pool]) {
            if (cudaEventCreateWithFlags(&slot.arrived, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&slot.consumed, cudaEventDisableTiming) != cudaSuccess) return QW_ECUDA;
        }
    }
    ctx.prefill_stream = stream.release();
    return QW_OK;
}

void qw_prefill_stream_drop(qw_ctx& ctx) { delete ctx.prefill_stream; }

namespace {
int stream_layout(qw_ctx& ctx, int rows, size_t bytes) {
    auto& work = *ctx.prefill_stream;
    ctx.prefill_lease_bytes = bytes;
    auto* workspace = qw_prefill_expert_workspace(ctx);
    if (!workspace || !work.map(workspace, bytes, rows)) return QW_ENOMEM;
    const int groups = ctx.config.capacity / qsa_pool;
    // The request leases this already bound part of the arena from the expert slots.
    const int attention_rows = std::min(rows, prefill_attention_rows);
    if (qw_qsa_batch_bind(ctx, attention_rows, groups, workspace, work.ring_begin) != QW_OK) {
        std::fprintf(stderr, "prefill budget rows=%d QSA bytes=%zu workspace=%zu\n",
                     rows, qw_qsa_batch_workspace_bytes(attention_rows, groups), work.ring_begin);
        return QW_ENOMEM;
    }
    return qw_prefill_layout_io(ctx, rows, workspace + work.arena_used,
                                 bytes - work.arena_used, work.io_used);
}
}

int qw_prefill_stream_layout(qw_ctx& ctx) {
    if (ctx.config.prefill_chunk > prefill_attention_rows &&
        stream_layout(ctx, prefill_joined_rows, prefill_joined_lease_bytes) != QW_OK) {
        ctx.config.prefill_chunk = prefill_attention_rows;
    }
    const int rows = std::min({ctx.config.capacity, ctx.config.prefill_chunk, uint32_t(prefill_attention_rows)});
    return stream_layout(ctx, rows, qw_prefill_lease(ctx.config, rows));
}

void qw_warm_mode(qw_ctx* ctx, int mode) {
    if (ctx && ctx->prefill_stream && mode >= 0 && mode <= static_cast<int>(WarmMode::demand))
        ctx->prefill_stream->warm_mode = static_cast<WarmMode>(mode);
}

int qw_abort_warm_once(qw_ctx* ctx, int stage) {
    if (!ctx || !ctx->prefill_stream || ctx->failed || ctx->state_dirty || stage < 1 || stage > 2)
        return QW_EINVAL;
    ctx->prefill_stream->abort_warm_copy = stage;
    return QW_OK;
}

int qw_restored_weights(qw_ctx* ctx, int32_t slots[6]) {
    if (!ctx || !slots || !ctx->prefill_stream || ctx->failed || ctx->state_dirty
        || !ctx->host_expert_base || !ctx->baseline_host_experts_device) return QW_EINVAL;
    const auto& lease = ctx->prefill_stream->lease;
    if (lease.warm != WarmMode::demand || lease.memory) return QW_EINVAL;
    std::fill_n(slots, 6, -1);
    const auto* workspace = qw_prefill_expert_workspace(*ctx);
    if (!workspace) return QW_EINVAL;
    auto weights = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[qw_slot_bytes(2)]);
    if (!weights) return QW_ENOMEM;
    size_t layer_offset = 0;
    for (int layer = 0; layer < QW_LAYERS; ++layer) {
        const int pool = layer_pool(layer);
        const size_t stride = qw_slot_bytes(pool), bytes = 2 * QW_GATE_BYTES[pool] + QW_DOWN_BYTES[pool];
        for (int expert = 0; expert < QW_EXPERTS; ++expert) {
            const int slot = ctx->staging[layer][expert];
            if (slot < 0) continue;
            const auto* target = ctx->pool[pool] + stride * slot;
            const bool displaced = lease.replaced_reference[pool].test(slot)
                && ctx->baseline_slots[layer][expert] != slot;
            const bool overlapped = target < lease.written_end && target + stride > workspace;
            int index = -1;
            if (slots[0] < 0 && displaced) index = 0;
            else if (slots[3] < 0 && overlapped) index = 3;
            if (index < 0) continue;
            if (cudaMemcpy(weights.get(), target, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                return QW_ECUDA;
            if (std::memcmp(weights.get(), ctx->host_expert_base + layer_offset + stride * expert, bytes) != 0)
                return QW_EFAILED;
            slots[index] = layer;
            slots[index + 1] = expert;
            slots[index + 2] = slot;
            if (slots[0] >= 0 && slots[3] >= 0) return QW_OK;
        }
        layer_offset += stride * QW_EXPERTS;
    }
    return QW_OK;
}

int qw_open_prefill_stream(qw_ctx& ctx, int rows, QvMoeStream** out) {
    auto* stream = ctx.prefill_stream;
    if (!stream || !qw_prefill_uses_jobs(&ctx, rows) || !ctx.prefill_job) return QW_EINVAL;
    const bool joined = rows > prefill_attention_rows;
    const int ordinary_rows = joined ? prefill_joined_rows
        : std::min({ctx.config.capacity, ctx.config.prefill_chunk, uint32_t(prefill_attention_rows)});
    constexpr int compact_rows = 1024;
    const bool compact = rows <= compact_rows && ordinary_rows > compact_rows &&
        (!ctx.adapt || ctx.baseline_resident_device) && !ctx.window_checkpoint;
    const int layout_rows = compact ? compact_rows : ordinary_rows;
    const size_t bytes = qw_prefill_lease(ctx.config, ordinary_rows);
    if (layout_rows != stream->capacity) {
        int status = stream_layout(ctx, layout_rows, bytes);
        if (status == QW_ENOMEM && compact) status = stream_layout(ctx, ordinary_rows, bytes);
        if (status != QW_OK) return status;
    }
    // Keep the logical expert mask from the original lease. Refill only slots
    // intersecting the range that the compact layout could overwrite.
    const size_t write_bytes = stream->capacity < ordinary_rows
        ? stream->arena_used + stream->io_used : bytes;
    auto& lease = stream->lease;
    const bool warm = rows >= 64 && stream->capacity < ordinary_rows && ctx.host_position != 0
        && ctx.saved && ctx.saved_position == ctx.host_position && ctx.baseline_host_experts_device;
    lease.warm = warm ? stream->warm_mode : WarmMode::off;
    if (lease.warm != WarmMode::off || stream->trace) {
        lease.reference_copies = lease.unused_reference = lease.restore_copies = 0;
        lease.reference_bytes = lease.restore_bytes = 0;
        lease.overlapping_slots = 0;
    }
    if (stream->trace) {
        stream->trace->reset();
        lease.trace = &stream->trace->workspace;
        stream->trace_written = write_bytes;
    }
    const int status = qw_lease_prefill_experts(ctx, stream->lease, write_bytes);
    if (status != QW_OK) return status;
    stream->n = rows;
    for (int pool = 0; pool < stream->ring_count(); ++pool) {
        for (auto& slot : stream->ring[pool]) {
            slot.layer = -1;
            slot.expert = -1;
            slot.in_use = false;
        }
    }
    *out = stream;
    return QW_OK;
}

int qw_close_prefill_stream(qw_ctx& ctx, QvMoeStream* state) {
    if (!state) return QW_OK;
    const int status = qw_restore_prefill_experts(ctx, state->lease);
    const auto& lease = state->lease;
    if (lease.warm != WarmMode::off && status == QW_OK) {
        const bool deferred = lease.warm == WarmMode::demand;
        std::fprintf(stderr,
            "warm prefill {\"rows\":%d,\"W\":%d,\"C\":0,\"reference_copies\":%u,\"unused_reference\":%u,"
            "\"unused_copies\":%u,\"restore_copies\":%u,\"reference_bytes\":%zu,\"restore_bytes\":%zu}\n",
            state->n, int(deferred), lease.reference_copies, lease.unused_reference,
            deferred ? 0 : lease.unused_reference, lease.restore_copies, lease.reference_bytes, lease.restore_bytes);
    }
    if (status != QW_OK) {
        cudaStreamSynchronize(ctx.compute);
        cudaStreamSynchronize(ctx.copy);
        ctx.failed = true;
    }
    return status;
}

void qw_emit_prefill_trace(const qw_ctx& ctx, const QvMoeStream& w) {
    if (w.trace) {
        w.trace->emit(ctx.host_position, w.n, w.capacity, ctx.prefill_lease_bytes, w.trace_written,
                      ctx.budget.expert_budget_bytes, ctx.budget.slots_per_pool,
                      w.lease.reference_bytes, w.lease.restore_bytes, w.lease.reference_copies,
                      w.lease.restore_copies, w.lease.overlapping_slots);
        auto& workspace = w.trace->workspace;
        for (int pool = 0; pool < 3; ++pool) {
            for (unsigned i = 0; i < ctx.budget.slots_per_pool[pool]; ++i) {
                if (w.lease.replaced_reference[pool].test(i)) workspace.flags[pool][i] |= 2;
            }
        }
        const size_t qsa = qw_qsa_batch_workspace_bytes(std::min(w.capacity, prefill_attention_rows),
                                                        ctx.config.capacity / qsa_pool);
        workspace.emit(ctx.host_position, ctx.config.capacity, w.lease.original_generation,
                       int(w.lease.warm), w.shared_ring, w.ring_begin, w.arena_used, w.io_used,
                       qsa, ctx.budget.slots_per_pool);
    }
}

int qw_prefill_stream_prefetch(qw_ctx& ctx, QvMoeStream& w, int layer) {
    if (layer >= QW_LAYERS) return QW_OK;
    // The former resident set is available before next-layer activations.
    // Other nonresident experts are scheduled from the actual routes.
    int slot = layer % 2 * half_ring;
    const int end = slot + bank_slots;
    auto* ring = w.ring_for(layer_pool(layer));
    const int32_t* resident = ctx.baseline_host_experts_device ? ctx.baseline_slots[layer] : ctx.staging[layer];
    for (int expert = 0; expert < QW_EXPERTS && slot < end; ++expert) {
        if (ctx.baseline_resident_device && !ctx.baseline_resident[layer][expert]) continue;
        if (resident[expert] < 0 || w.lease.table[layer][expert] >= 0) continue;
        // A fresh ring is opened per chunk and each layer is prefetched once.
        if (w.trace) w.trace->layers[layer].actions[expert] = 'p';
        const int status = copy_slot(ctx, ring[slot++], layer, expert, w.lease.trace);
        if (status != QW_OK) return status;
    }
    return QW_OK;
}

int qw_prefill_stream_save(qw_ctx& ctx, QvMoeStream& w, int first, const float* mixed, const float* write_gate,
                            int n) {
    const auto stream = ctx.compute;
    const bool ok = cudaMemcpyAsync(w.mixed + size_t(first) * width, mixed, size_t(n) * width * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
        cudaMemcpyAsync(w.write_gate + size_t(first) * streams, write_gate, size_t(n) * streams * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    return ok ? QW_OK : QW_ECUDA;
}

int qw_prefill_stream_layer(qw_ctx& ctx, QvMoeStream& w, int layer, float* residual, uint32_t& misses,
                             int cpu_threshold) {
    const auto stream = ctx.compute;
    if (ctx.prefill_mixed_probe && (layer == 0 || layer == 20 || layer == 39)) {
        const size_t values = size_t(w.n) * width;
        const int index = layer == 0 ? 0 : layer == 20 ? 1 : 2;
        if (ctx.prefill_mixed_rows != w.n ||
            cudaMemcpyAsync(ctx.prefill_mixed_probe + index * values, w.mixed, values * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return QW_ECUDA;
    }
    const auto* slots = ctx.slot_table + (ctx.budget.slot_generation * QW_LAYERS + layer) * QW_EXPERTS;
    for (int first = 0; first < w.n; first += prefill_attention_rows) {
        const int count = std::min(w.n - first, prefill_attention_rows);
        qw19::Range router("router", first, count);
        const int status = qw_route_rows(ctx, w.router, w.routes + first,
            w.mixed + size_t(first) * width, layer, count, false);
        if (status != QW_OK) return status;
    }
    qw19::Range sort("sort");
    int status = qw_sort_prefill_routes(ctx, w.routes, slots, w.n, w.indexed, cpu_threshold);
    if (status != QW_OK) return status;
    sort.close();
    qw19::Range reads("route_reads");
    const auto read = [&](void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    };
    if (!read(w.host->counts, w.indexed.counts, sizeof(w.host->counts)) ||
        !read(w.host->offsets, w.indexed.offsets, sizeof(w.host->offsets)) ||
        !read(w.host->classes, w.indexed.classes, sizeof(w.host->classes)) ||
        !read(&w.host->error, &ctx.dev->err, sizeof(w.host->error)) || cudaStreamSynchronize(stream) != cudaSuccess)
        return QW_ECUDA;
    reads.close();
    if (w.host->error != QW_OK) return static_cast<int>(w.host->error);

    if (w.trace) {
        auto& row = w.trace->layers[layer];
        row.nt = cpu_threshold;
        std::memcpy(row.counts, w.host->counts, sizeof(row.counts));
        for (int i = 0; i < QW_EXPERTS; ++i) row.classes[i] = char('0' + w.host->classes[i]);
    }

    bool copied_reference = false;
    if (w.lease.warm != WarmMode::off) {
        const int pool = layer_pool(layer);
        const size_t stride = qw_slot_bytes(pool);
        auto& touched = w.lease.replaced_reference[pool];
        for (int expert = 0; expert < QW_EXPERTS; ++expert) {
            const int slot = w.lease.table[layer][expert];
            if (slot < 0 || slot == ctx.staging[layer][expert]) continue;
            if (w.host->counts[expert] == 0) {
                ++w.lease.unused_reference;
                continue;
            }
            if (w.lease.warm != WarmMode::demand || touched.test(slot)) continue;
            if (w.abort_warm_copy == 1) {
                w.abort_warm_copy = 0;
                return QW_EFAILED;
            }
            // Restore this physical slot even if uploading one of its planes fails.
            touched.set(slot);
            qw19::Range ref("reference", pool, slot);
            status = qw_copy_prefill_expert(ctx, layer, expert, ctx.pool[pool] + stride * slot, ctx.copy,
                                            w.lease.trace ? &w.lease.trace->reference : nullptr);
            if (status != QW_OK) return status;
            ++w.lease.reference_copies;
            w.lease.reference_bytes += 2 * QW_GATE_BYTES[pool] + QW_DOWN_BYTES[pool];
            if (w.abort_warm_copy == 2) {
                w.abort_warm_copy = 0;
                return QW_EFAILED;
            }
            copied_reference = true;
        }
        if (copied_reference && cudaEventRecord(ctx.copied, ctx.copy) != cudaSuccess) return QW_ECUDA;
    }
    status = plan_cpu_jobs(*w.host, layer);
    qw19::Range first_job("cpu_start", 0);
    if (status == QW_OK) status = start_cpu_job(ctx, w, layer, w.host->jobs[0]);
    first_job.close();
    if (status != QW_OK) return status;
    const auto& dense = ctx.dense[layer + 1];
    const void* weights[] = {dense[SharedRouter], dense[SharedGate], dense[SharedUp], dense[SharedDown]};
    for (int first = 0; first < w.n; first += prefill_attention_rows) {
        const int count = std::min(w.n - first, prefill_attention_rows);
        qw19::Range shared("shared", first, count);
        status = qw_shared_batch(weights, w.mixed + size_t(first) * width, count, w.packed,
            w.gate, w.up, w.shared_down + size_t(first) * width, w.shared_scale + first, stream);
        if (status != QW_OK) return status;
    }
    int known = 0;
    for (int expert = 0; expert < QW_EXPERTS; ++expert) {
        if (w.host->classes[expert] == MoeResident) known += w.host->counts[expert];
    }
    misses += w.n * route_count - known;
    if (known) {
        if (copied_reference && cudaStreamWaitEvent(stream, ctx.copied, 0) != cudaSuccess) return QW_ECUDA;
        const int pool = layer_pool(layer);
        status = project(ctx, w, layer, ctx.pool[pool], qw_slot_bytes(pool), slots, w.lease.table[layer], 0);
        if (status != QW_OK) return status;
    }
    status = streamed(ctx, w, layer);
    if (status != QW_OK) return status;
    qw19::Range wait("cpu_finish", 0);
    status = qw_finish_prefill_job(ctx, w.down, w.host->jobs[0].n_rows);
    wait.close();
    qw19::Range second("cpu_start", 1);
    if (status == QW_OK) status = start_cpu_job(ctx, w, layer, w.host->jobs[1]);
    second.close();
    qw19::Range finish("cpu_finish", 1);
    if (status == QW_OK) status = qw_finish_prefill_job(ctx, w.down, w.host->jobs[1].n_rows);
    if (status != QW_OK) return status;
    finish.close();
    qw19::Range merge("merge");
    merge_experts<<<dim3(width / threads, w.n), threads, 0, stream>>>(w.routes,
        w.indexed.rank_to_sorted, w.down, w.shared_down, w.shared_scale, w.write_gate, residual, ctx.dev);
    return launch_status();
}

int qw_prefill_mixed_probe(qw_ctx* ctx, float* out, int rows) {
    if (!ctx || ctx->state_dirty || (out ? !qw_prefill_uses_jobs(ctx, rows) || rows > 4096 : rows != 0))
        return QW_EINVAL;
    ctx->prefill_mixed_probe = out;
    ctx->prefill_mixed_rows = rows;
    return QW_OK;
}

int qw_prefill_job_probe(qw_ctx* ctx, const int32_t* counts, int experts, const float* mixed, float* down) {
    if (!ctx || ctx->failed || ctx->state_dirty || !ctx->prefill_job || !qw_prefill_job_idle(*ctx) ||
        experts < 0 || experts > prefill_job_experts || (experts && (!counts || !mixed || !down))) return QW_EINVAL;
    if (experts == 0) return QW_OK;
    QvMoeStream w;
    if (cudaHostAlloc(&w.host, sizeof(HostRouting), cudaHostAllocDefault) != cudaSuccess) return QW_ENOMEM;
    int rows = 0;
    for (int expert = 0; expert < QW_EXPERTS; ++expert) {
        const int count = expert < experts ? counts[expert] : 0;
        if (count < 0 || count > 16) return QW_EINVAL;
        w.host->counts[expert] = count;
        w.host->offsets[expert] = rows;
        w.host->classes[expert] = MoeCpu;
        rows += count;
    }
    if (rows == 0) return QW_OK;
    int status = plan_cpu_jobs(*w.host, 0);
    if (status != QW_OK) return status;
    std::array<int32_t, prefill_job_rows * 2> reverse;
    for (int row = 0; row < rows; ++row) reverse[row] = rows - 1 - row;
    const size_t values = size_t(rows) * width;
    const size_t row_bytes = size_t(rows) * sizeof(int32_t);
    void* memory = nullptr;
    if (cudaMalloc(&memory, 2 * values * sizeof(float) + row_bytes + sizeof(PrefillJobSpec)) != cudaSuccess)
        return QW_ENOMEM;
    const auto owner = std::unique_ptr<void, decltype(&cudaFree)>(memory, cudaFree);
    w.mixed = static_cast<float*>(memory);
    w.down = w.mixed + values;
    w.indexed.sorted_rows = reinterpret_cast<int32_t*>(w.down + values);
    w.job_spec = reinterpret_cast<PrefillJobSpec*>(w.indexed.sorted_rows + rows);
    const auto stream = ctx->compute;
    if (cudaMemsetAsync(&ctx->dev->err, 0, sizeof(ctx->dev->err), stream) != cudaSuccess ||
        cudaMemcpyAsync(w.mixed, mixed, values * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(w.indexed.sorted_rows, reverse.data(), row_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        status = QW_ECUDA;
    for (const auto& job : w.host->jobs) {
        if (status == QW_OK) status = start_cpu_job(*ctx, w, 0, job);
        if (status == QW_OK) status = qw_finish_prefill_job(*ctx, w.down, job.n_rows);
    }
    if (status == QW_OK &&
        (cudaMemcpyAsync(down, w.down, values * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
         cudaMemcpyAsync(&w.host->error, &ctx->dev->err, sizeof(w.host->error), cudaMemcpyDeviceToHost, stream) != cudaSuccess))
        status = QW_ECUDA;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        ctx->failed = true;
        return QW_ECUDA;
    }
    return status == QW_OK ? static_cast<int>(w.host->error) : status;
}
