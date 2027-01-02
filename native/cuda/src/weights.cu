#include "profile_ranges.hpp"
#include "engine.cuh"
#include "doorbell.cuh"
#include "expert_stream.cuh"
#include "prefill_trace.hpp"
#include "qsa_batch.cuh"

#include <algorithm>
#include <bitset>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

namespace {
constexpr int table_entries = QW_LAYERS * QW_EXPERTS;
constexpr size_t adapt_bytes = table_entries * sizeof(uint32_t);
constexpr int max_swaps = 32;
struct SlotChange { int pool, old_slot, new_slot; };
}

struct QvAdapt {
    uint32_t* device_counts{};
    uint32_t* host_counts{};
    int32_t* table{};
    int32_t initial[QW_LAYERS][QW_EXPERTS];
    SlotChange changes[max_swaps];
    cudaEvent_t counts_ready{}, copy_done{}, published{};
    uint32_t boundary{};
    int pending{};
    bool publication_pending{};

    ~QvAdapt() {
        if (counts_ready) cudaEventDestroy(counts_ready);
        if (copy_done) cudaEventDestroy(copy_done);
        if (published) cudaEventDestroy(published);
        if (device_counts) cudaFree(device_counts);
        if (host_counts) cudaFreeHost(host_counts);
        if (table) cudaFreeHost(table);
    }
};

namespace {
constexpr int tensor_count = 760;
constexpr int pool_slots[3] = {8 * QW_EXPERTS, 24 * QW_EXPERTS, 8 * QW_EXPERTS};

constexpr int pool_for(int layer) { return layer < 8 ? 0 : layer < 32 ? 1 : 2; }
constexpr size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t{255}; }

int cuda_failed(qw_ctx& ctx) {
    ctx.failed = true;
    return QW_ECUDA;
}

bool valid_role(int layer, int role) {
    if (layer == -1) return role >= HeadNorm && role < QW_DENSE_ROLES;
    if (layer < 0 || layer >= QW_LAYERS || role < 0) return false;
    if (role < GdnQkvGate) return true;
    if (role < QsaQ) return layer % 4 != 3;
    if (role < PleKey) return layer % 4 == 3;
    return role < HeadNorm && layer == 1;
}

__global__ void publish_slot_generation(QvDev* dev, uint32_t generation) {
    dev->slot_gen = generation;
}

cudaError_t upload_plane(qw_ctx& ctx, uint8_t* dst, const void* src, size_t bytes, cudaStream_t stream,
                         ExpertUploads* uploads = nullptr) {
    if (!ctx.host_expert_base) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
    const size_t offset = reinterpret_cast<uintptr_t>(src) - reinterpret_cast<uintptr_t>(ctx.host_expert_base);
    if (offset >= ctx.host_expert_bytes || bytes > ctx.host_expert_bytes - offset) return cudaErrorInvalidValue;
    const size_t first = std::min(bytes, ctx.host_expert_chunk - offset % ctx.host_expert_chunk);
    const auto result = cudaMemcpyAsync(dst, src, first, cudaMemcpyHostToDevice, stream);
    if (result != cudaSuccess) return result;
    if (uploads) uploads->submitted(first);
    if (first == bytes) return result;
    // CUDA rejects one copy crossing adjacent host registrations.
    const auto tail = cudaMemcpyAsync(dst + first, static_cast<const uint8_t*>(src) + first,
                                      bytes - first, cudaMemcpyHostToDevice, stream);
    if (uploads && tail == cudaSuccess) uploads->submitted(bytes - first);
    return tail;
}
}

int qw_load_dense(qw_ctx* ctx, const qw_tensor* tensors, int count) {
    if (!ctx || !tensors || count != tensor_count || ctx->dense_ready) return QW_EINVAL;
    if (ctx->failed) return QW_EFAILED;
    bool occupied[QW_LAYERS + 1][QW_DENSE_ROLES]{};
    const size_t limit = ctx->budget.dense_bytes + ctx->budget.dense_alignment_bytes;
    size_t offset = 0, payload = 0;
    for (int i = 0; i < count; ++i) {
        const auto& t = tensors[i];
        if (!t.host || !t.bytes || t.bytes > limit || !valid_role(t.layer, t.role)) return QW_EINVAL;
        const int layer = t.layer + 1;
        if (occupied[layer][t.role] || aligned(t.bytes) > limit - offset) return QW_EINVAL;
        occupied[layer][t.role] = true;
        offset += aligned(t.bytes);
        payload += t.bytes;
    }
    if (payload != ctx->budget.dense_bytes || offset != limit) return QW_EINVAL;
    offset = 0;
    for (int i = 0; i < count; ++i) {
        const auto& t = tensors[i];
        auto* dst = ctx->arena + offset;
        if (cudaMemcpyAsync(dst, t.host, t.bytes, cudaMemcpyHostToDevice, ctx->copy) != cudaSuccess) {
            cudaStreamSynchronize(ctx->copy);
            return cuda_failed(*ctx);
        }
        ctx->dense[t.layer + 1][t.role] = dst;
        offset += aligned(t.bytes);
    }
    if (cudaStreamSynchronize(ctx->copy) != cudaSuccess) return cuda_failed(*ctx);
    if (ctx->prefill || (ctx->config.flags & QW_FLAG_QSA_BATCH)) {
        const int status = qw_qsa_batch_load(*ctx);
        if (status != QW_OK) return status;
    }
    ctx->dense_ready = true;
    return QW_OK;
}

int qw_slots_configure(qw_ctx* ctx, const int32_t slots[3]) {
    if (!ctx || !slots || ctx->configured) return QW_EINVAL;
    if (ctx->failed) return QW_EFAILED;
    size_t total = 0;
    for (int pool = 0; pool < 3; ++pool) {
        if (slots[pool] < 0 || slots[pool] > pool_slots[pool]) return QW_EINVAL;
        total += slots[pool] * qw_slot_bytes(pool);
    }
    if (total > ctx->budget.expert_budget_bytes) return QW_ENOMEM;
    ctx->pool[1] = ctx->pool[0] + slots[0] * qw_slot_bytes(0);
    ctx->pool[2] = ctx->pool[1] + slots[1] * qw_slot_bytes(1);
    for (int i = 0; i < 3; ++i) ctx->budget.slots_per_pool[i] = slots[i];
    ctx->budget.expert_bytes = total;
    std::memset(ctx->staging, 0xFF, sizeof(ctx->staging));
    ctx->configured = true;
    return QW_OK;
}

int qw_register_expert_memory(void* host, size_t bytes) {
    if (qw_check_device() != QW_OK) return -1;
    return static_cast<int>(cudaHostRegister(host, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped));
}

int qw_unregister_expert_memory(void* host) {
    return static_cast<int>(cudaHostUnregister(host));
}

int qw_expert_source(qw_ctx* ctx, const void* base, size_t bytes, size_t chunk) {
    if (!ctx || ctx->configured || ctx->failed || !base || !bytes ||
        chunk < qw_slot_bytes(2)) return QW_EINVAL;
    ctx->host_expert_base = static_cast<const uint8_t*>(base);
    ctx->host_expert_bytes = bytes;
    ctx->host_expert_chunk = chunk;
    return QW_OK;
}

int qw_slot_fill(qw_ctx* ctx, int layer, int expert, int slot,
                  const void* gate, const void* up, const void* down) {
    if (!ctx || !ctx->configured || ctx->published || layer < 0 || layer >= QW_LAYERS ||
        expert < 0 || expert >= QW_EXPERTS || slot < 0 || !gate || !up || !down) return QW_EINVAL;
    if (ctx->failed) return QW_EFAILED;
    const int pool = pool_for(layer);
    if (static_cast<uint32_t>(slot) >= ctx->budget.slots_per_pool[pool] ||
        ctx->staging[layer][expert] >= 0 || ctx->occupied[pool][slot]) return QW_EINVAL;
    auto* dst = ctx->pool[pool] + qw_slot_bytes(pool) * slot;
    const size_t size = QW_GATE_BYTES[pool];
    const void* source[] = {gate, up, down};
    const size_t sizes[] = {size, size, QW_DOWN_BYTES[pool]};
    for (int plane = 0; plane < 3; ++plane) {
        const auto copy = upload_plane(*ctx, dst, source[plane], sizes[plane], ctx->copy);
        if (copy != cudaSuccess) {
            std::fprintf(stderr, "expert upload layer=%d expert=%d plane=%d: %s\n",
                         layer, expert, plane, cudaGetErrorString(copy));
            cudaStreamSynchronize(ctx->copy);
            return cuda_failed(*ctx);
        }
        dst += sizes[plane];
    }
    ctx->staging[layer][expert] = slot;
    ctx->occupied[pool][slot] = true;
    return QW_OK;
}

int qw_slot_table_publish(qw_ctx* ctx) {
    if (!ctx || !ctx->dense_ready || !ctx->configured || ctx->published) return QW_EINVAL;
    if (ctx->failed) return QW_EFAILED;
    const uint32_t gen = 1 - ctx->budget.slot_generation;
    auto* inactive = ctx->slot_table + table_entries * gen;
    if (cudaMemcpyAsync(inactive, ctx->staging, sizeof(ctx->staging), cudaMemcpyHostToDevice, ctx->copy) != cudaSuccess ||
        cudaEventRecord(ctx->copied, ctx->copy) != cudaSuccess ||
        cudaStreamWaitEvent(ctx->compute, ctx->copied, 0) != cudaSuccess) return cuda_failed(*ctx);
    publish_slot_generation<<<1, 1, 0, ctx->compute>>>(ctx->dev, gen);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(ctx->compute) != cudaSuccess) return cuda_failed(*ctx);
    size_t free_bytes, total_bytes;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return cuda_failed(*ctx);
    if (free_bytes < QW_MIN_FREE_BYTES) {
        ctx->failed = true;
        return QW_ENOMEM;
    }
    ctx->budget.slot_generation = gen;
    ctx->published = true;
    return QW_OK;
}

void qw_adapt_drop(qw_ctx& ctx) { delete ctx.adapt; }

static int baseline_residency(qw_ctx* ctx, const uint8_t* resident,
                              const uint32_t slots[3], uint64_t expert_budget,
                              const int32_t (*reference)[QW_EXPERTS]) {
    if (!ctx || !resident || !slots || !ctx->adapt || ctx->failed || ctx->host_position ||
        ctx->baseline_resident_device || ctx->baseline_mapped_staging ||
        expert_budget > ctx->budget.expert_budget_bytes) return QW_EINVAL;
    const auto* mask = reinterpret_cast<const uint8_t (*)[QW_EXPERTS]>(resident);
    uint32_t seen[3]{};
    std::bitset<24 * QW_EXPERTS> occupied[3];
    for (int layer = 0; layer < QW_LAYERS; ++layer) {
        const int pool = pool_for(layer);
        for (int expert = 0; expert < QW_EXPERTS; ++expert) {
            const int live = ctx->staging[layer][expert];
            if (!mask[layer][expert]) {
                if (live >= 0) return QW_EINVAL;
                continue;
            }
            const int slot = reference[layer][expert];
            if (slot < 0 || static_cast<uint32_t>(slot) >= slots[pool] ||
                static_cast<size_t>(slot) >= occupied[pool].size() || occupied[pool].test(slot))
                return QW_EINVAL;
            if (slots[pool] != ctx->budget.slots_per_pool[pool] ||
                (live >= 0 ? live != slot : ctx->occupied[pool][slot])) return QW_EINVAL;
            occupied[pool].set(slot);
            ++seen[pool];
        }
    }
    size_t offset = 0;
    for (int pool = 0; pool < 3; ++pool) {
        if (seen[pool] != slots[pool]) return QW_EINVAL;
        ctx->baseline_pool_offset[pool] = offset;
        offset += slots[pool] * qw_slot_bytes(pool);
    }
    if (offset > expert_budget) return QW_EINVAL;
    {
        const auto* host = ctx->host_expert_base;
        const uint8_t* device = nullptr;
        for (size_t offset = 0; offset < ctx->host_expert_bytes; offset += ctx->host_expert_chunk) {
            void* mapped = nullptr;
            if (cudaHostGetDevicePointer(&mapped, const_cast<uint8_t*>(host + offset), 0) != cudaSuccess)
                return QW_ECUDA;
            if (offset == 0) device = static_cast<const uint8_t*>(mapped);
            if (reinterpret_cast<uintptr_t>(mapped) != reinterpret_cast<uintptr_t>(device) + offset)
                return QW_ENOTIMPL;
        }
        if (!device) return QW_EINVAL;
        const auto staging = cudaMalloc(&ctx->baseline_mapped_staging, QW_ROUTED * qw_slot_bytes(2));
        if (staging != cudaSuccess) return qw_cuda_status(staging);
        ctx->baseline_host_experts_device = device;
        const auto allocated = cudaMalloc(&ctx->baseline_mapped_hits, sizeof(*ctx->baseline_mapped_hits));
        if (allocated != cudaSuccess) return qw_cuda_status(allocated);
        if (cudaMemsetAsync(ctx->baseline_mapped_hits, 0, sizeof(*ctx->baseline_mapped_hits), ctx->copy) != cudaSuccess)
            return cuda_failed(*ctx);
    }
    std::memcpy(ctx->baseline_slots, reference, sizeof(ctx->baseline_slots));
    const size_t bytes = sizeof(ctx->baseline_resident);
    const auto allocation = cudaMalloc(&ctx->baseline_resident_device, bytes);
    if (allocation != cudaSuccess) return qw_cuda_status(allocation);
    std::memcpy(ctx->baseline_resident, resident, bytes);
    if (cudaMemcpyAsync(ctx->baseline_resident_device, ctx->baseline_resident, bytes,
                        cudaMemcpyHostToDevice, ctx->copy) != cudaSuccess ||
        cudaStreamSynchronize(ctx->copy) != cudaSuccess) return cuda_failed(*ctx);
    ctx->baseline_expert_budget = expert_budget;
    return QW_OK;
}

int qw_baseline_fitted_residency(qw_ctx* ctx, const int32_t* reference,
                                  const uint32_t slots[3], uint64_t expert_budget) {
    if (!ctx || !reference || expert_budget != ctx->budget.expert_budget_bytes) return QW_EINVAL;
    const auto* table = reinterpret_cast<const int32_t (*)[QW_EXPERTS]>(reference);
    uint8_t resident[QW_LAYERS][QW_EXPERTS]{};
    for (int layer = 0; layer < QW_LAYERS; ++layer) {
        for (int expert = 0; expert < QW_EXPERTS; ++expert) {
            if (table[layer][expert] < -1) return QW_EINVAL;
            resident[layer][expert] = table[layer][expert] >= 0;
        }
    }
    return baseline_residency(ctx, resident[0], slots, expert_budget, table);
}

int qw_baseline_mapped_count(qw_ctx* ctx, uint64_t* count) {
    if (!ctx || !count) return QW_EINVAL;
    *count = 0;
    if (!ctx->baseline_mapped_hits) return QW_OK;
    if (cudaMemcpyAsync(count, ctx->baseline_mapped_hits, sizeof(*count), cudaMemcpyDeviceToHost,
                        ctx->compute) != cudaSuccess ||
        cudaStreamSynchronize(ctx->compute) != cudaSuccess) return cuda_failed(*ctx);
    return QW_OK;
}

int qw_adapt_open(qw_ctx* ctx) {
    if (!ctx || ctx->adapt || !ctx->published || ctx->failed || ctx->pending_window ||
        !ctx->host_expert_base) return QW_EINVAL;
    auto adapt = std::unique_ptr<QvAdapt>(new (std::nothrow) QvAdapt{});
    if (!adapt) return QW_ENOMEM;
    cudaError_t allocation;
    if ((allocation = cudaEventCreateWithFlags(&adapt->counts_ready, cudaEventDisableTiming)) != cudaSuccess ||
        (allocation = cudaEventCreateWithFlags(&adapt->copy_done, cudaEventDisableTiming)) != cudaSuccess ||
        (allocation = cudaEventCreateWithFlags(&adapt->published, cudaEventDisableTiming)) != cudaSuccess ||
        (allocation = cudaMalloc(&adapt->device_counts, adapt_bytes)) != cudaSuccess ||
        (allocation = cudaHostAlloc(&adapt->host_counts, adapt_bytes, cudaHostAllocDefault)) != cudaSuccess ||
        (allocation = cudaHostAlloc(&adapt->table, sizeof(ctx->staging), cudaHostAllocDefault)) != cudaSuccess) {
        return qw_cuda_status(allocation);
    }
    if (cudaMemsetAsync(adapt->device_counts, 0, adapt_bytes, ctx->compute) != cudaSuccess ||
        cudaMemcpyAsync(&ctx->dev->route_counts, &adapt->device_counts, sizeof(adapt->device_counts),
                        cudaMemcpyHostToDevice, ctx->compute) != cudaSuccess ||
        cudaStreamSynchronize(ctx->compute) != cudaSuccess) {
        cudaStreamSynchronize(ctx->compute);
        return QW_ECUDA;
    }
    std::memcpy(adapt->initial, ctx->staging, sizeof(ctx->staging));
    ctx->adapt = adapt.release();
    return QW_OK;
}

int qw_adapt_counts(qw_ctx* ctx, const uint32_t** counts) {
    if (!ctx || !ctx->adapt || !counts || ctx->failed || ctx->state_dirty) return QW_EINVAL;
    qw19::Range trace("adapt_counts", static_cast<int>(ctx->host_position));
    auto& adapt = *ctx->adapt;
    if (cudaMemcpyAsync(adapt.host_counts, adapt.device_counts, adapt_bytes,
                        cudaMemcpyDeviceToHost, ctx->compute) != cudaSuccess ||
        cudaEventRecord(adapt.counts_ready, ctx->compute) != cudaSuccess ||
        cudaEventSynchronize(adapt.counts_ready) != cudaSuccess) return cuda_failed(*ctx);
    *counts = adapt.host_counts;
    return QW_OK;
}

int qw_adapt_set_counts(qw_ctx* ctx, const uint32_t* counts) {
    if (!ctx || !ctx->adapt || ctx->failed || ctx->state_dirty) return QW_EINVAL;
    auto* destination = ctx->adapt->device_counts;
    const auto status = counts ? cudaMemcpyAsync(destination, counts, adapt_bytes,
                                                  cudaMemcpyHostToDevice, ctx->compute)
                               : cudaMemsetAsync(destination, 0, adapt_bytes, ctx->compute);
    if (status != cudaSuccess || cudaStreamSynchronize(ctx->compute) != cudaSuccess) return cuda_failed(*ctx);
    return QW_OK;
}

int qw_adapt_cancel(qw_ctx* ctx) {
    if (!ctx || !ctx->adapt || ctx->failed) return QW_EINVAL;
    auto& adapt = *ctx->adapt;
    if (adapt.pending && cudaEventSynchronize(adapt.copy_done) != cudaSuccess) return cuda_failed(*ctx);
    adapt.pending = 0;
    return QW_OK;
}

int qw_adapt_swap(qw_ctx* ctx, qw_expert_swap* swaps, int count, uint32_t boundary) {
    if (!ctx || !ctx->adapt || !swaps || count < 1 || count > max_swaps || ctx->failed ||
        ctx->state_dirty || ctx->pending_window || ctx->adapt->pending ||
        boundary < ctx->host_position) return QW_EINVAL;
    qw19::Range trace("adapt_swap", static_cast<int>(ctx->host_position));
    auto& adapt = *ctx->adapt;
    if (adapt.publication_pending) {
        // The ABI also allows consecutive swaps with no decode synchronization between them.
        // Wait before rewriting the pinned table or reusing slots from the previous generation.
        if (cudaEventSynchronize(adapt.published) != cudaSuccess) return cuda_failed(*ctx);
        adapt.publication_pending = false;
    }
    auto& prepared = adapt.changes;
    for (int i = 0; i < count; ++i) {
        const auto& swap = swaps[i];
        if (swap.layer < 0 || swap.layer >= QW_LAYERS || swap.expert < 0 ||
            swap.expert >= QW_EXPERTS || swap.victim < 0 || swap.victim >= QW_EXPERTS ||
            !swap.gate || !swap.up || !swap.down || ctx->staging[swap.layer][swap.expert] >= 0) return QW_EINVAL;
        const int old = ctx->staging[swap.layer][swap.victim];
        if (old < 0 || (swap.old_slot != -1 && swap.old_slot != old)) return QW_EINVAL;
        const int pool = pool_for(swap.layer);
        for (int j = 0; j < i; ++j) {
            if (swaps[j].layer == swap.layer &&
                (swaps[j].expert == swap.expert || swaps[j].victim == swap.victim)) return QW_EINVAL;
        }
        const int limit = static_cast<int>(ctx->budget.slots_per_pool[pool]);
        const auto available = [&](int slot) {
            if (ctx->occupied[pool][slot]) return false;
            for (int j = 0; j < i; ++j)
                if (prepared[j].pool == pool && prepared[j].new_slot == slot) return false;
            return true;
        };
        int fresh = swap.new_slot;
        if (fresh == -1) {
            for (fresh = 0; fresh < limit && !available(fresh); ++fresh) {}
            if (fresh == limit) return QW_ENOMEM;
        } else if (fresh < 0 || fresh >= limit || !available(fresh)) return QW_EINVAL;
        prepared[i] = {pool, old, fresh};
    }
    std::memcpy(adapt.table, ctx->staging, sizeof(ctx->staging));
    const auto abandon = [&] {
        cudaStreamSynchronize(ctx->copy);
        return cuda_failed(*ctx);
    };
    for (int i = 0; i < count; ++i) {
        const auto& swap = swaps[i];
        const auto [pool, old_slot, new_slot] = prepared[i];
        auto* target = ctx->pool[pool] + qw_slot_bytes(pool) * new_slot;
        const size_t gate = QW_GATE_BYTES[pool];
        if (upload_plane(*ctx, target, swap.gate, gate, ctx->copy) != cudaSuccess ||
            upload_plane(*ctx, target + gate, swap.up, gate, ctx->copy) != cudaSuccess ||
            upload_plane(*ctx, target + 2 * gate, swap.down, QW_DOWN_BYTES[pool], ctx->copy) != cudaSuccess) {
            return abandon();
        }
        adapt.table[swap.layer * QW_EXPERTS + swap.expert] = new_slot;
        adapt.table[swap.layer * QW_EXPERTS + swap.victim] = -1;
    }
    const uint32_t epoch = 1 - ctx->budget.slot_generation;
    auto* table = ctx->slot_table + table_entries * epoch;
    if (cudaMemcpyAsync(table, adapt.table, sizeof(ctx->staging), cudaMemcpyHostToDevice, ctx->copy) != cudaSuccess ||
        cudaEventRecord(adapt.copy_done, ctx->copy) != cudaSuccess) return abandon();
    // Submit the copy stream before the next graph so WDDM can overlap the transfer.
    const auto submitted = cudaStreamQuery(ctx->copy);
    if (submitted != cudaSuccess && submitted != cudaErrorNotReady) return abandon();
    for (int i = 0; i < count; ++i) {
        swaps[i].old_slot = prepared[i].old_slot;
        swaps[i].new_slot = prepared[i].new_slot;
    }
    adapt.boundary = boundary;
    adapt.pending = count;
    return QW_OK;
}

int qw_adapt_advance(qw_ctx* ctx, int prefill) {
    if (!ctx || !ctx->adapt || ctx->failed || ctx->state_dirty || ctx->pending_window) return QW_EINVAL;
    qw19::Range trace("adapt_advance", static_cast<int>(ctx->host_position));
    auto& adapt = *ctx->adapt;
    if (!adapt.pending || (!prefill && ctx->host_position < adapt.boundary)) return QW_OK;
    if (ctx->host_position > adapt.boundary || cudaStreamWaitEvent(ctx->compute, adapt.copy_done, 0) != cudaSuccess)
        return cuda_failed(*ctx);
    const uint32_t epoch = 1 - ctx->budget.slot_generation;
    publish_slot_generation<<<1, 1, 0, ctx->compute>>>(ctx->dev, epoch);
    if (cudaGetLastError() != cudaSuccess || cudaEventRecord(adapt.published, ctx->compute) != cudaSuccess) {
        // Publication may already have run. Retain both generations until teardown.
        return cuda_failed(*ctx);
    }
    adapt.publication_pending = true;
    std::memcpy(ctx->staging, adapt.table, sizeof(ctx->staging));
    for (int i = 0; i < adapt.pending; ++i) {
        const auto [pool, old_slot, new_slot] = adapt.changes[i];
        ctx->occupied[pool][old_slot] = false;
        ctx->occupied[pool][new_slot] = true;
    }
    adapt.pending = 0;
    ctx->budget.slot_generation = epoch;
    if (prefill) {
        if (cudaEventSynchronize(adapt.published) != cudaSuccess) return cuda_failed(*ctx);
        adapt.publication_pending = false;
    }
    return QW_OK;
}
int qw_copy_prefill_expert(qw_ctx& ctx, int layer, int expert, uint8_t* target, cudaStream_t stream,
                           ExpertUploads* uploads) {
    if (!ctx.host_expert_base || !target || layer < 0 || layer >= QW_LAYERS || expert < 0 ||
        expert >= QW_EXPERTS) return QW_EINVAL;
    const int pool = pool_for(layer);
    const size_t stride = qw_slot_bytes(pool);
    size_t offset = 0;
    for (int before = 0; before < layer; ++before) {
        offset += QW_EXPERTS * qw_slot_bytes(pool_for(before));
    }
    offset += stride * expert;
    if (offset >= ctx.host_expert_bytes || stride > ctx.host_expert_bytes - offset) return QW_EINVAL;
    const auto* source = ctx.host_expert_base + offset;
    const size_t gate = QW_GATE_BYTES[pool];
    if (upload_plane(ctx, target, source, gate, stream, uploads) != cudaSuccess ||
        upload_plane(ctx, target + gate, source + gate, gate, stream, uploads) != cudaSuccess ||
        upload_plane(ctx, target + 2 * gate, source + 2 * gate, QW_DOWN_BYTES[pool], stream, uploads) != cudaSuccess) {
        return QW_ECUDA;
    }
    return QW_OK;
}

int qw_adapt_reset(qw_ctx* ctx) {
    if (!ctx || !ctx->adapt || ctx->failed || ctx->state_dirty || ctx->host_position != 0) return QW_EINVAL;
    if (qw_adapt_cancel(ctx) != QW_OK || cudaStreamSynchronize(ctx->compute) != cudaSuccess)
        return cuda_failed(*ctx);
    auto& adapt = *ctx->adapt;
    adapt.publication_pending = false;
    if (std::memcmp(ctx->staging, adapt.initial, sizeof(ctx->staging)) != 0) {
        std::memset(ctx->occupied, 0, sizeof(ctx->occupied));
        for (int layer = 0; layer < QW_LAYERS; ++layer) {
            const int pool = pool_for(layer);
            for (int expert = 0; expert < QW_EXPERTS; ++expert) {
                const int slot = adapt.initial[layer][expert];
                if (slot < 0) continue;
                ctx->occupied[pool][slot] = true;
                if (ctx->staging[layer][expert] == slot) continue;
                auto* target = ctx->pool[pool] + qw_slot_bytes(pool) * slot;
                if (qw_copy_prefill_expert(*ctx, layer, expert, target, ctx->copy) != QW_OK)
                    return cuda_failed(*ctx);
            }
        }
        std::memcpy(adapt.table, adapt.initial, sizeof(ctx->staging));
        const uint32_t epoch = 1 - ctx->budget.slot_generation;
        auto* table = ctx->slot_table + table_entries * epoch;
        if (cudaMemcpyAsync(table, adapt.table, sizeof(ctx->staging), cudaMemcpyHostToDevice, ctx->copy) != cudaSuccess ||
            cudaEventRecord(adapt.copy_done, ctx->copy) != cudaSuccess ||
            cudaStreamWaitEvent(ctx->compute, adapt.copy_done, 0) != cudaSuccess) return cuda_failed(*ctx);
        publish_slot_generation<<<1, 1, 0, ctx->compute>>>(ctx->dev, epoch);
        if (cudaGetLastError() != cudaSuccess) return cuda_failed(*ctx);
        std::memcpy(ctx->staging, adapt.initial, sizeof(ctx->staging));
        ctx->budget.slot_generation = epoch;
    }
    return qw_adapt_set_counts(ctx, nullptr);
}

int qw_slot_witness(qw_ctx* ctx, int32_t* table, size_t entries, uint32_t state[6]) {
    if (!ctx || !ctx->adapt || ctx->failed || ctx->state_dirty || !table || entries != table_entries || !state)
        return QW_EINVAL;
    QvDev device{};
    if (cudaStreamSynchronize(ctx->compute) != cudaSuccess || cudaStreamSynchronize(ctx->copy) != cudaSuccess
        || cudaMemcpy(&device, ctx->dev, sizeof(device), cudaMemcpyDeviceToHost) != cudaSuccess)
        return cuda_failed(*ctx);
    if (device.slot_gen > 1 || device.slot_gen != ctx->budget.slot_generation
        || device.position != ctx->host_position || device.gdn_bank != ctx->gdn_bank)
        return QW_EFAILED;
    if (cudaMemcpy(table, ctx->slot_table + device.slot_gen * table_entries, sizeof(ctx->staging),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return cuda_failed(*ctx);
    if (std::memcmp(table, ctx->staging, sizeof(ctx->staging)) != 0) return QW_EFAILED;
    state[0] = device.position;
    state[1] = device.slot_gen;
    state[2] = device.gdn_bank;
    state[3] = ctx->pending_window;
    state[4] = ctx->adapt->pending;
    state[5] = ctx->adapt->pending ? ctx->adapt->boundary : 0;
    return QW_OK;
}

int qw_lease_prefill_experts(qw_ctx& ctx, PrefillExpertLease& lease, size_t write_bytes) {
    if (!ctx.published || ctx.failed || !ctx.host_expert_base || lease.memory) return QW_EINVAL;
    auto* base = qw_prefill_expert_workspace(ctx);
    if (!base || write_bytes > ctx.prefill_lease_bytes) return QW_ENOMEM;
    // Finish the previous table publication before reusing its alternate table and slots.
    if (ctx.adapt && ctx.adapt->pending) return QW_EINVAL;
    if (ctx.adapt && ctx.adapt->publication_pending) {
        if (cudaEventSynchronize(ctx.adapt->published) != cudaSuccess) return cuda_failed(ctx);
        ctx.adapt->publication_pending = false;
    }
    const bool baseline = ctx.baseline_resident_device != nullptr;
    if (baseline && ctx.baseline_expert_budget < ctx.prefill_lease_bytes) return QW_ENOMEM;
    const size_t baseline_lease = baseline
        ? (ctx.baseline_expert_budget - ctx.prefill_lease_bytes) & ~size_t{255} : 0;
    const bool mapped = ctx.baseline_host_experts_device != nullptr;
    if (mapped && cudaStreamSynchronize(ctx.compute) != cudaSuccess) return cuda_failed(ctx);
    for (auto& slots : lease.replaced_reference) slots.reset();
    std::memcpy(lease.table, mapped ? ctx.baseline_slots : ctx.staging, sizeof(lease.table));
    for (int layer = 0; layer < QW_LAYERS; ++layer) {
        const int pool = pool_for(layer);
        auto* start = ctx.pool[pool];
        const size_t bytes = qw_slot_bytes(pool);
        for (int expert = 0; expert < QW_EXPERTS; ++expert) {
            if (lease.trace && ctx.staging[layer][expert] >= 0)
                lease.trace->flags[pool][ctx.staging[layer][expert]] = 1;
            auto& slot = lease.table[layer][expert];
            if (slot < 0) continue;
            const size_t slot_end = bytes * (slot + 1);
            if (baseline && (!ctx.baseline_resident[layer][expert] ||
                ctx.baseline_pool_offset[pool] + slot_end > baseline_lease)) {
                slot = -1;
            } else if (start + slot_end > base) {
                if (baseline) return QW_EINVAL;
                slot = -1;
            }
        }
    }
    if (mapped && lease.warm != WarmMode::demand) {
        for (int layer = 0; layer < QW_LAYERS; ++layer) {
            const int pool = pool_for(layer);
            const size_t bytes = qw_slot_bytes(pool);
            for (int expert = 0; expert < QW_EXPERTS; ++expert) {
                const int slot = lease.table[layer][expert];
                if (slot < 0 || ctx.staging[layer][expert] == slot) continue;
                qw19::Range ref("reference", pool, slot);
                if (qw_copy_prefill_expert(ctx, layer, expert, ctx.pool[pool] + bytes * slot, ctx.copy,
                                           lease.trace ? &lease.trace->reference : nullptr) != QW_OK)
                    return cuda_failed(ctx);
                lease.replaced_reference[pool].set(slot);
                if (lease.warm == WarmMode::observe || (ctx.config.flags & QW_FLAG_PREFILL_TRACE)) {
                    ++lease.reference_copies;
                    lease.reference_bytes += 2 * QW_GATE_BYTES[pool] + QW_DOWN_BYTES[pool];
                }
            }
        }
    }
    lease.original_generation = ctx.budget.slot_generation;
    const uint32_t generation = 1 - lease.original_generation;
    auto* target = ctx.slot_table + table_entries * generation;
    if (cudaMemcpyAsync(target, lease.table, sizeof(lease.table), cudaMemcpyHostToDevice, ctx.copy) != cudaSuccess ||
        cudaEventRecord(ctx.copied, ctx.copy) != cudaSuccess ||
        cudaStreamWaitEvent(ctx.compute, ctx.copied, 0) != cudaSuccess) {
        cudaStreamSynchronize(ctx.copy);
        return cuda_failed(ctx);
    }
    publish_slot_generation<<<1, 1, 0, ctx.compute>>>(ctx.dev, generation);
    if (cudaGetLastError() != cudaSuccess) {
        cudaStreamSynchronize(ctx.copy);
        return cuda_failed(ctx);
    }
    ctx.budget.slot_generation = generation;
    lease.memory = base;
    lease.written_end = base + write_bytes;
    return QW_OK;
}

int qw_restore_prefill_experts(qw_ctx& ctx, PrefillExpertLease& lease) {
    qw19::Range scope("restore_phase");
    if (!lease.memory || ctx.failed) return QW_EINVAL;
    if (cudaStreamSynchronize(ctx.compute) != cudaSuccess || cudaStreamSynchronize(ctx.copy) != cudaSuccess) {
        return cuda_failed(ctx);
    }
    for (int layer = 0; layer < QW_LAYERS; ++layer) {
        const int pool = pool_for(layer);
        const size_t bytes = qw_slot_bytes(pool);
        for (int expert = 0; expert < QW_EXPERTS; ++expert) {
            const int32_t original_slot = ctx.staging[layer][expert];
            if (original_slot < 0) continue;
            if (!ctx.baseline_resident_device && lease.table[layer][expert] >= 0) continue;
            auto* target = ctx.pool[pool] + bytes * original_slot;
            if (!lease.replaced_reference[pool].test(original_slot) &&
                (target >= lease.written_end ||
                 (ctx.baseline_resident_device && target + bytes <= lease.memory))) continue;
            auto* uploads = lease.trace ? &lease.trace->restore : nullptr;
            const unsigned before = uploads ? uploads->calls : 0;
            qw19::Range restore("restore", pool, original_slot);
            if (qw_copy_prefill_expert(ctx, layer, expert, target, ctx.copy, uploads) != QW_OK)
                return cuda_failed(ctx);
            if (uploads) lease.trace->flags[pool][original_slot] |= uploads->calls - before == 4 ? 12 : 4;
            if (lease.warm != WarmMode::off || (ctx.config.flags & QW_FLAG_PREFILL_TRACE)) {
                // Occupied slots intersecting the write range are distinct from
                // those restored only because reference placement changed.
                if (target < lease.written_end && target + bytes > lease.memory) ++lease.overlapping_slots;
                ++lease.restore_copies;
                lease.restore_bytes += 2 * QW_GATE_BYTES[pool] + QW_DOWN_BYTES[pool];
            }
        }
    }
    if (cudaEventRecord(ctx.copied, ctx.copy) != cudaSuccess ||
        cudaStreamWaitEvent(ctx.compute, ctx.copied, 0) != cudaSuccess) return cuda_failed(ctx);
    publish_slot_generation<<<1, 1, 0, ctx.compute>>>(ctx.dev, lease.original_generation);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(ctx.compute) != cudaSuccess) return cuda_failed(ctx);
    ctx.budget.slot_generation = lease.original_generation;
    lease.memory = nullptr;
    return QW_OK;
}

// Isolated Windows qualification. Exercise the actual publication, fitted mask,
// lease and restore paths above the old arena cap without opening a model.
extern "C" QW_API int qw_test_expanded_pool_v1(uint64_t* verified) {
    if (!verified) return QW_EINVAL;
    *verified = 0;
    const int ready = qw_check_device();
    if (ready != QW_OK) return ready;
    constexpr size_t mib = 1024 * 1024;
    constexpr size_t chunk = 1024 * mib;
    constexpr int count = 17 * QW_EXPERTS;
    constexpr size_t stride = qw_slot_bytes(1);
    constexpr size_t bytes = count * stride;
    constexpr size_t prefix = 8 * QW_EXPERTS * qw_slot_bytes(0);
    constexpr size_t host_bytes = prefix + bytes;
    constexpr size_t tables = 2 * table_entries * sizeof(int32_t);
    constexpr size_t cursor = (sizeof(QvDev) + 255) & ~size_t{255};
    constexpr size_t arena = cursor + tables + bytes;
    static_assert(bytes == 7888 * mib && count == 4352);
    size_t available, total;
    if (cudaMemGetInfo(&available, &total) != cudaSuccess) return QW_ECUDA;
    if (available < arena + 1244 * mib) return QW_ENOMEM;

    // Match the server's 1 GiB host registrations. Destroy the context first
    // so it fences all asynchronous reads before the host pages are unpinned.
    struct Host {
        std::unique_ptr<uint8_t[]> storage;
        uint8_t* data{};
        size_t registered{};
        ~Host() {
            for (size_t i = 0; i < registered; i += size_t{1} << 30)
                cudaHostUnregister(data + i);
        }
    } host;
    host.storage.reset(new (std::nothrow) uint8_t[host_bytes + 4095]);
    if (!host.storage) return QW_ENOMEM;
    host.data = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(host.storage.get()) + 4095) & ~uintptr_t{4095});
    for (size_t i = 0; i < host_bytes; i += chunk) {
        const size_t n = std::min(chunk, host_bytes - i);
        const auto status = cudaHostRegister(host.data + i, n, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (status != cudaSuccess) return qw_cuda_status(status);
        host.registered += n;
    }
    auto ctx = std::unique_ptr<qw_ctx, decltype(&qw_close)>(new (std::nothrow) qw_ctx{}, qw_close);
    if (!ctx) return QW_ENOMEM;
    if (cudaMemGetInfo(&available, &total) != cudaSuccess) return QW_ECUDA;
    if (available < arena + 1244 * mib) return QW_ENOMEM;
    const auto alloc = cudaMalloc(&ctx->arena, arena);
    if (alloc != cudaSuccess) return qw_cuda_status(alloc);
    if (cudaStreamCreateWithFlags(&ctx->compute, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ctx->copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->copied, cudaEventDisableTiming) != cudaSuccess ||
        cudaMemset(ctx->arena, 0, cursor + tables) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) return QW_ECUDA;
    ctx->dev = reinterpret_cast<QvDev*>(ctx->arena);
    ctx->slot_table = reinterpret_cast<int32_t*>(ctx->arena + cursor);
    ctx->pool[0] = ctx->arena + cursor + tables;
    ctx->budget.expert_budget_bytes = bytes;
    ctx->dense_ready = true;
    const int32_t slots[3] = {0, count, 0};
    int status = qw_expert_source(ctx.get(), host.data, host_bytes, chunk);
    if (status != QW_OK) return status;
    status = qw_slots_configure(ctx.get(), slots);
    if (status != QW_OK) return status;

    auto* expected = host.data + prefix;
    // Every word differs even across a 4 GiB wrap. Fill ALL slots before checking.
    for (size_t i = 0; i < bytes / sizeof(uint64_t); ++i)
        reinterpret_cast<uint64_t*>(expected)[i] = (i + 1) * 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < count; ++i) {
        const auto* p = expected + i * stride;
        status = qw_slot_fill(ctx.get(), 8 + i / QW_EXPERTS, i % QW_EXPERTS,
            i, p, p + QW_GATE_BYTES[1], p + 2 * QW_GATE_BYTES[1]);
        if (status != QW_OK) return status;
    }
    status = qw_slot_table_publish(ctx.get());
    if (status != QW_OK) return status;
    status = qw_adapt_open(ctx.get());
    if (status != QW_OK) return status;
    status = qw_baseline_fitted_residency(ctx.get(), &ctx->staging[0][0], ctx->budget.slots_per_pool, bytes);
    if (status != QW_OK) return status;
    constexpr size_t block = 16 * mib;
    auto scratch = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[block]);
    if (!scratch) return QW_ENOMEM;
    const auto verify = [&]() -> int {
        uint32_t gen = 0;
        if (cudaMemcpy(&gen, &ctx->dev->slot_gen, sizeof(gen), cudaMemcpyDeviceToHost) != cudaSuccess)
            return QW_ECUDA;
        if (gen != 1 || ctx->budget.slot_generation != gen) return QW_EFAILED;
        if (cudaMemcpy(scratch.get(), ctx->slot_table + table_entries, sizeof(ctx->staging),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return QW_ECUDA;
        if (std::memcmp(scratch.get(), ctx->staging, sizeof(ctx->staging))) return QW_EFAILED;
        for (size_t i = 0; i < bytes; i += block) {
            const size_t n = std::min(block, bytes - i);
            if (cudaMemcpy(scratch.get(), ctx->pool[1] + i, n, cudaMemcpyDeviceToHost) != cudaSuccess)
                return QW_ECUDA;
            if (std::memcmp(scratch.get(), expected + i, n)) {
                std::fprintf(stderr, "expanded pool mismatch in block starting at %zu\n", i);
                return QW_EFAILED;
            }
        }
        return QW_OK;
    };
    status = verify();
    if (status != QW_OK) return status;
    for (size_t size : {prefill_expert_lease_bytes, prefill_joined_lease_bytes}) {
        PrefillExpertLease lease{};
        ctx->prefill_lease_bytes = size;
        status = qw_lease_prefill_experts(*ctx, lease, size);
        if (status != QW_OK) return status;
        if (lease.memory != ctx->pool[1] + (bytes - size) || ctx->budget.slot_generation != 0)
            return QW_EFAILED;
        for (int i = 0; i < count; ++i) {
            const int want = (i + 1) * stride <= bytes - size ? i : -1;
            if (lease.table[8 + i / QW_EXPERTS][i % QW_EXPERTS] != want) return QW_EFAILED;
        }
        if (cudaMemsetAsync(lease.memory, 0, size, ctx->compute) != cudaSuccess) return QW_ECUDA;
        status = qw_restore_prefill_experts(*ctx, lease);
        if (status != QW_OK) return status;
        status = verify();
        if (status != QW_OK) return status;
        *verified += bytes;
    }
    return QW_OK;
}
