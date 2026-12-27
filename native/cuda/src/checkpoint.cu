#include "qsa.cuh"
#include "gdn.cuh"
#include <cstring>

namespace {
constexpr size_t tail_bytes = qsa_layers * (qsa_pool - 1) * qsa_index * sizeof(half);

__global__ void k_restore_cursor(QvDev* dev, const QvDev* saved) {
    const int i = threadIdx.x;
    if (i < gdn_state_layers) dev->gdn_oldest[i] = saved ? saved->gdn_oldest[i] : 0;
    if (i < qsa_layers) {
        dev->n_rows[i] = saved ? saved->n_rows[i] : 0;
        dev->contiguous[i] = saved ? saved->contiguous[i] : 0;
    }
    if (i == 0) {
        dev->position = saved ? saved->position : 0;
        dev->k = 1;
        dev->n_miss_cur = 0;
        dev->n_miss_token = 0;
        dev->err = QW_OK;
        dev->window_tentative = 0;
    }
}

__global__ void k_select_gdn_bank(QvDev* dev, uint32_t bank) {
    dev->gdn_bank = bank;
    dev->window_tentative = 0;
}
}

int qw_accept_gdn_shadow(qw_ctx& ctx) {
    k_select_gdn_bank<<<1, 1, 0, ctx.compute>>>(ctx.dev, ctx.gdn_bank ^ 1);
    const int status = qw_sync_status(ctx.compute, qw_cuda_status(cudaGetLastError()));
    if (status == QW_ENOMEM) {
        k_select_gdn_bank<<<1, 1, 0, ctx.compute>>>(ctx.dev, ctx.gdn_bank);
        if (qw_sync_status(ctx.compute, qw_cuda_status(cudaGetLastError())) == QW_OK) return status;
    }
    if (status != QW_OK) {
        ctx.failed = true;
        return QW_ECUDA;
    }
    ctx.gdn_bank ^= 1;
    return QW_OK;
}

int qw_checkpoint_state(qw_ctx& context, int op, void* storage, bool rings_only) {
    auto* ctx = &context;
    const auto stream = ctx->compute;
    auto* gdn = static_cast<uint8_t*>(storage);
    const size_t matrix_bytes = rings_only ? 0 : gdn_matrix_bytes;
    auto* ple = gdn + matrix_bytes + gdn_ring_bytes;
    auto* index = ple + ctx->budget.ple_bytes;
    auto* cursor = reinterpret_cast<QvDev*>(index + tail_bytes);
    auto* tail = qw_qsa_cache(*ctx, qsa_pool - 1).tail;
    const auto transfer = [&](void* current, void* snapshot, size_t bytes) -> int {
        if (op == QW_CHECKPOINT_SAVE)
            return qw_cuda_status(cudaMemcpyAsync(snapshot, current, bytes, cudaMemcpyDeviceToDevice, stream));
        if (op == QW_CHECKPOINT_RESTORE)
            return qw_cuda_status(cudaMemcpyAsync(current, snapshot, bytes, cudaMemcpyDeviceToDevice, stream));
        return qw_cuda_status(cudaMemsetAsync(current, 0, bytes, stream));
    };

    int status = QW_OK;
    if (!rings_only && ctx->gdn_bank == 0) {
        status = transfer(ctx->gdn, gdn, gdn_matrix_bytes + gdn_ring_bytes);
    } else {
        if (!rings_only) status = transfer(qw_active_gdn(*ctx), gdn, gdn_matrix_bytes);
        if (status == QW_OK) status = transfer(qw_gdn_ring(*ctx), gdn + matrix_bytes, gdn_ring_bytes);
    }
    if (status == QW_OK && !rings_only)
        status = qw_inject_allocation_error(*ctx, QW_TEST_ALLOC_CHECKPOINT);
    if (status == QW_OK) status = transfer(ctx->ple, ple, ctx->budget.ple_bytes);
    if (status == QW_OK) status = transfer(tail, index, tail_bytes);
    if (status != QW_OK) return status;
    if (op == QW_CHECKPOINT_SAVE) {
        return transfer(ctx->dev, cursor, sizeof(QvDev));
    }
    // The bank and both doorbell counters are outside the checkpoint state.
    k_restore_cursor<<<1, 32, 0, stream>>>(ctx->dev, op == QW_CHECKPOINT_RESTORE ? cursor : nullptr);
    return qw_cuda_status(cudaGetLastError());
}

int qw_restore_state(qw_ctx& ctx, void* storage, bool rings_only) {
    const auto restore = [&] {
        return qw_sync_status(ctx.compute, qw_checkpoint_state(ctx, QW_CHECKPOINT_RESTORE, storage, rings_only));
    };
    const int status = restore();
    return status == QW_ENOMEM ? restore() : status;
}

int qw_checkpoint(qw_ctx* ctx, int op, int slot, uint32_t position) {
    if (!ctx || ctx->failed || ctx->pending_window || slot != 0) return QW_EINVAL;
    if (op == QW_CHECKPOINT_SAVE) {
        if (ctx->state_dirty || position != ctx->host_position) return QW_EINVAL;
    } else if (op == QW_CHECKPOINT_RESTORE) {
        if (!ctx->saved || position != ctx->saved_position || position > ctx->host_position) return QW_EINVAL;
    } else if (op != QW_CHECKPOINT_RESET || position != 0) {
        return QW_EINVAL;
    }
    const bool stage = op == QW_CHECKPOINT_SAVE && ctx->prefill;
    void* storage = stage ? qw_prefill_rollback_buffer(*ctx) : ctx->checkpoint;
    const int status = qw_sync_status(ctx->compute, qw_checkpoint_state(*ctx, op, storage));
    if (status != QW_OK) {
        ctx->failed = status != QW_ENOMEM;
        if (op != QW_CHECKPOINT_SAVE) ctx->state_dirty = true;
        if (op == QW_CHECKPOINT_SAVE && !stage) ctx->saved = false;
        return status;
    }
    if (op == QW_CHECKPOINT_SAVE) {
        if (stage) qw_prefill_publish_checkpoint(*ctx);
        ctx->saved = true;
        ctx->saved_position = position;
    } else {
        ctx->state_dirty = false;
        ctx->host_position = position;
        if (op == QW_CHECKPOINT_RESET) ctx->saved = false;
    }
    return QW_OK;
}

namespace {
// Restore only the cursor fields consumed by k_restore_cursor. Do not persist
// the device address of route_counts or any fields after it.
size_t state_bytes(const qw_ctx& ctx) {
    return gdn_matrix_bytes + gdn_ring_bytes + ctx.budget.ple_bytes + tail_bytes
        + offsetof(QvDev, routes);
}
}

extern "C" QW_API int qw_cache_staging(void** buffer, size_t bytes) {
    if (!bytes) {
        const int status = qw_cuda_status(cudaFreeHost(*buffer));
        *buffer = nullptr;
        return status;
    }
    return qw_cuda_status(cudaHostAlloc(buffer, bytes, cudaHostAllocDefault));
}

extern "C" QW_API size_t qw_cache_state_bytes(const qw_ctx* ctx) {
    return state_bytes(*ctx);
}

extern "C" QW_API int qw_cache_state(qw_ctx* ctx, int save, uint32_t position,
        void* bytes, size_t length, void* staging, size_t staging_bytes) {
    if (ctx->failed || ctx->state_dirty || ctx->pending_window || !ctx->prefill
        || length != state_bytes(*ctx) || staging_bytes < length
        || position > ctx->config.capacity || (save && position != ctx->host_position))
        return QW_EINVAL;
    void* storage = save ? qw_prefill_rollback_buffer(*ctx) : ctx->checkpoint;
    int status;
    if (save) {
        status = qw_checkpoint_state(*ctx, QW_CHECKPOINT_SAVE, storage);
        if (status == QW_OK)
            status = qw_cuda_status(cudaMemcpyAsync(staging, storage, length, cudaMemcpyDeviceToHost, ctx->compute));
        status = qw_sync_status(ctx->compute, status);
        if (status == QW_OK) std::memcpy(bytes, staging, length);
        return status;
    }
    QvDev saved{};
    std::memcpy(&saved, static_cast<const uint8_t*>(bytes) + length - offsetof(QvDev, routes),
                offsetof(QvDev, routes));
    if (saved.position != position) return QW_EINVAL;
    for (const uint32_t oldest : saved.gdn_oldest)
        if (oldest >= gdn_ring_slots) return QW_EINVAL;
    for (int layer = 0; layer < qsa_layers; ++layer)
        if (saved.n_rows[layer] > qsa_rows || saved.contiguous[layer] > 1) return QW_EINVAL;
    std::memcpy(staging, bytes, length);
    status = qw_cuda_status(cudaMemcpyAsync(storage, staging, length, cudaMemcpyHostToDevice, ctx->compute));
    status = qw_sync_status(ctx->compute, status);
    if (status == QW_OK) status = qw_restore_state(*ctx, storage);
    if (status == QW_OK) {
        ctx->host_position = position;
        ctx->saved_position = position;
        ctx->saved = true;
    } else {
        ctx->state_dirty = true;
        ctx->saved = false;
    }
    return status;
}

extern "C" QW_API size_t qw_cache_history_bytes(uint32_t position) {
    return qsa_layers * (2 * size_t(position) * qsa_kv_blocks * sizeof(block_q8_0)
                         + size_t(position / qsa_pool) * qsa_index * sizeof(half));
}

extern "C" QW_API int qw_cache_history(qw_ctx* ctx, int save, uint32_t position,
        void* bytes, size_t length, void* staging, size_t staging_bytes,
        int (*stream)(void*, void*, size_t), void* user) {
    if (ctx->failed || ctx->state_dirty || ctx->pending_window || !staging_bytes
        || position > ctx->config.capacity || length != qw_cache_history_bytes(position)
        || (save ? position > ctx->host_position : ctx->host_position != 0))
        return QW_EINVAL;
    auto* host = static_cast<uint8_t*>(bytes);
    const auto transfer = [&](void* device, size_t count) -> int {
        auto* dev = static_cast<uint8_t*>(device);
        while (count) {
            const size_t n = count < staging_bytes ? count : staging_bytes;
            if (!save) {
                if (stream) {
                    if (!stream(user, staging, n)) return QW_EFAILED;
                } else std::memcpy(staging, host, n);
            }
            const auto result = save
                ? cudaMemcpyAsync(staging, dev, n, cudaMemcpyDeviceToHost, ctx->compute)
                : cudaMemcpyAsync(dev, staging, n, cudaMemcpyHostToDevice, ctx->compute);
            const int status = qw_sync_status(ctx->compute, qw_cuda_status(result));
            if (status != QW_OK) return status;
            if (save) {
                if (stream) {
                    if (!stream(user, staging, n)) return QW_EFAILED;
                } else std::memcpy(host, staging, n);
            }
            if (!stream) host += n;
            dev += n;
            count -= n;
        }
        return QW_OK;
    };
    const size_t kv = size_t(position) * qsa_kv_blocks * sizeof(block_q8_0);
    const size_t index = size_t(position / qsa_pool) * qsa_index * sizeof(half);
    for (int layer = qsa_pool - 1; layer < QW_LAYERS; layer += qsa_pool) {
        const auto region = qw_qsa_cache(*ctx, layer);
        int status = transfer(region.k, kv);
        if (status == QW_OK) status = transfer(region.v, kv);
        if (status == QW_OK) status = transfer(region.pool, index);
        if (status != QW_OK) return status;
    }
    return QW_OK;
}
