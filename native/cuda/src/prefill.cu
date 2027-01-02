#include "profile_ranges.hpp"
#include "c2.cuh"
#include "doorbell.cuh"
#include "expert_stream.cuh"
#include "gdn.cuh"
#include "mmq.h"
#include "mmvq.h"
#include "prefill_stream.cuh"
#include "moe_sort.cuh"
#include "qsa.cuh"
#include "qsa_batch.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace {
constexpr int tile = gdn_prefill_tile;
constexpr int batch_logit_tile = 16;
constexpr int vocab = 248320;
constexpr int threads = 128;
constexpr int q8 = GGML_TYPE_Q8_0;

struct Host { uint32_t error; };

struct Device {
    float mixed[tile][width];
    float write_gate[tile][streams];
    float normalized[tile][residual_width];
    float gates[tile][residual_width];
    float low[tile][hc_rank + streams];
    float hit[tile][width];
};
static_assert(offsetof(Device, normalized) % alignof(QsaTile) == 0);
static_assert(tile >= qsa_projection_tile);

int checked(cudaError_t status) {
    if (status == cudaSuccess) return QW_OK;
    std::fprintf(stderr, "prefill CUDA: %s\n", cudaGetErrorString(status));
    return qw_cuda_status(status);
}

int launch_status() { return checked(cudaGetLastError()); }
}

struct QvPrefill {
    QvPrefill() = default;
    QvPrefill(const QvPrefill&) = delete;
    QvPrefill& operator=(const QvPrefill&) = delete;

    Host* host{};
    uint8_t* device_storage{};
    Device* device{};
    qw_token_input* host_rows{}, *rows{};
    float* residual{}, *host_logits{}, *logits{};
    void* packed{}, *rollback{};
    size_t device_bytes{};
    int row_capacity{}, logit_capacity{};
    uint32_t head_frontier{};
    int last_head_col{};

    ~QvPrefill() {
        if (host) cudaFreeHost(host);
        if (host_rows) cudaFreeHost(host_rows);
        if (host_logits) cudaFreeHost(host_logits);
        if (device_storage) cudaFree(device_storage);
    }

    static std::unique_ptr<QvPrefill> allocate(cudaStream_t stream, int n, int logit_rows, size_t rollback_bytes) {
        auto work = std::unique_ptr<QvPrefill>(new (std::nothrow) QvPrefill{});
        if (!work) return {};
        const size_t row_bytes = n * sizeof(qw_token_input);
        const size_t logit_bytes = size_t(logit_rows) * vocab * sizeof(float);
        const size_t packed_bytes = qw_mmq_packed_bytes(residual_width, tile);
        const size_t offset = offsetof(Device, normalized);
        work->device_bytes = offset + std::max({sizeof(Device) - offset,
            qw_gdn_chunk_scratch(tile), sizeof(QsaTile)});
        const auto align = [](size_t value) { return (value + 255) & ~size_t{255}; };
        const size_t needed = align(work->device_bytes) + align(packed_bytes) + align(rollback_bytes);
        size_t free, total;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) return {};
        if (free < needed + QW_MIN_FREE_BYTES) {
            std::fprintf(stderr, "prefill workspace rows=%d logit_rows=%d free=%zu need=%zu reserve=%llu\n",
                         n, logit_rows, free, needed, static_cast<unsigned long long>(QW_MIN_FREE_BYTES));
            return {};
        }
        if (cudaHostAlloc(&work->host, sizeof(Host), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&work->host_rows, row_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&work->host_logits, logit_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&work->device_storage, needed) != cudaSuccess ||
            cudaMemsetAsync(work->device_storage, 0, needed, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) return {};
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < QW_MIN_FREE_BYTES) return {};
        auto* cursor = work->device_storage;
        const auto take = [&](size_t bytes) { auto* part = cursor; cursor += align(bytes); return part; };
        work->device = reinterpret_cast<Device*>(take(work->device_bytes));
        work->packed = take(packed_bytes);
        work->rollback = take(rollback_bytes);
        *work->host = {};
        work->row_capacity = n;
        work->logit_capacity = logit_rows;
        return work;
    }
};

namespace {
__global__ void k_begin_prefill(QvDev* dev) {
    dev->k = 1;
    dev->err = QW_OK;
    dev->n_miss_cur = 0;
    dev->n_miss_token = 0;
}

__global__ void k_position(QvDev* dev, uint32_t position) { dev->position = position; }

__global__ void k_validate_logits(QvDev* dev, const float* logits, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        if (!isfinite(logits[i])) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
    }
}

int read_result(qw_ctx& ctx, QvPrefill& work) {
    if (checked(cudaMemcpyAsync(&work.host->error, &ctx.dev->err, sizeof(work.host->error),
                                cudaMemcpyDeviceToHost, ctx.compute)) != QW_OK ||
        checked(cudaStreamSynchronize(ctx.compute)) != QW_OK) return QW_ECUDA;
    return static_cast<int>(work.host->error);
}

int hc(qw_ctx& ctx, QvPrefill& work, float* residual, int site, int n) {
    qw19::Range scope("hc", site, n);
    auto& d = *work.device;
    return qw_hc_mmq(ctx, site, residual, d.normalized[0], d.low[0], d.gates[0],
                       d.mixed[0], d.write_gate[0], work.packed, n);
}

int gdn_tile(qw_ctx& ctx, QvPrefill& work, float* residual, int layer, int n) {
    qw19::Range scope("gdn", layer, n);
    auto& d = *work.device;
    GdnChunkResult result{};
    const size_t bytes = work.device_bytes - offsetof(Device, normalized);
    const int status = qw_launch_gdn_chunk(ctx, d.normalized[0], bytes, d.mixed[0], layer, n, result);
    if (status != QW_OK) return status;
    return qw_launch_hc_post(ctx, residual, result.output, d.write_gate[0], n);
}

using LogitCallback = int (*)(void*, const float*, int, int);

int qsa_layer(qw_ctx& ctx, QvPrefill& work, int layer, int offset, int end) {
    qw19::Range scope("qsa", layer, offset);
    const int n = std::min(end - offset, prefill_attention_rows);
    const uint32_t position = ctx.host_position + offset;
    auto* residual = work.residual + size_t(offset) * residual_width;
    auto& d = *work.device;
    auto& qsa = *reinterpret_cast<QsaTile*>(d.normalized[0]);
    const auto stream = ctx.compute;
    for (int first = 0; first < n; first += qsa_projection_tile) {
        const int count = std::min(n - first, qsa_projection_tile);
        int status = hc(ctx, work, residual + size_t(first) * residual_width, 2 * layer, count);
        if (status != QW_OK) return status;
        if (ctx.layer_probe && offset + first + count == end &&
            qw_probe_layer(ctx, layer, LayerProbe::AttentionInput, d.mixed[count - 1]) != QW_OK)
            return QW_ECUDA;
        k_position<<<1, 1, 0, stream>>>(ctx.dev, position + first);
        if (launch_status() != QW_OK) return QW_ECUDA;
        status = qw_qsa_batch_project(ctx, qsa, work.packed, d.mixed[0], d.write_gate[0], layer, first, count);
        if (status != QW_OK) return status;
    }
    k_position<<<1, 1, 0, stream>>>(ctx.dev, position);
    if (launch_status() != QW_OK) return QW_ECUDA;
    const int pooled = qw_qsa_batch_pool(ctx, layer, n);
    if (pooled != QW_OK) return pooled;
    for (int first = 0; first < n; first += qsa_attention_tile) {
        const int count = std::min(n - first, qsa_attention_tile);
        const int visible = (position + first + count) / qsa_pool;
        k_position<<<1, 1, 0, stream>>>(ctx.dev, position + first);
        if (launch_status() != QW_OK) return QW_ECUDA;
        const float* write_gate = nullptr;
        int status = qw_qsa_batch_attend(ctx, qsa, work.packed, layer, first, count, visible, &write_gate);
        if (status == QW_OK) {
            status = qw_launch_hc_post(ctx, residual + size_t(first) * residual_width, qsa.output,
                                       write_gate, count);
        }
        if (status != QW_OK) return status;
    }
    return QW_OK;
}

int head(qw_ctx& ctx, QvPrefill& work, int n, bool all, LogitCallback callback, void* user, qw_token_output& out) {
    const auto stream = ctx.compute;
    for (int first = all ? 0 : n - 1; first < n; first += work.logit_capacity) {
        const int count = std::min(n - first, work.logit_capacity);
        int status = hc(ctx, work, work.residual + size_t(first) * residual_width, 2 * QW_LAYERS, count);
        if (status != QW_OK) return status;
        status = qw_mmq_pack_decode_q8(work.device->mixed[0], work.packed, width, count, stream);
        if (status != QW_OK) return status;
        status = qw_mmq(q8, ctx.dense[0][Head], work.packed, work.logits, vocab, count, width, stream);
        if (status != QW_OK) return status;
        k_validate_logits<<<1024, threads, 0, stream>>>(ctx.dev, work.logits, count * vocab);
        if (launch_status() != QW_OK ||
            cudaMemcpyAsync(work.host_logits, work.logits, size_t(count) * vocab * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return QW_ECUDA;
        status = read_result(ctx, work);
        if (status != QW_OK) return status;
        if (first + count == n) {
            const auto* last = work.host_logits + size_t(count - 1) * vocab;
            out.next_token = static_cast<uint32_t>(std::max_element(last, last + vocab) - last);
            work.last_head_col = count - 1;
        }
        if (callback && callback(user, work.host_logits, first, count) != 0) return QW_EFAILED;
    }
    return QW_OK;
}

struct QsaProbe { int layer; float* mixed; };

int probe_mixed(qw_ctx& ctx, QvPrefill& work, int n, const QsaProbe& probe) {
    for (int first = 0; first < n; first += tile) {
        const int count = std::min(n - first, tile);
        const int status = hc(ctx, work, work.residual + size_t(first) * residual_width, 2 * probe.layer, count);
        if (status != QW_OK) return status;
        if (cudaMemcpyAsync(probe.mixed + size_t(first) * width, work.device->mixed[0],
                            size_t(count) * width * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute) !=
            cudaSuccess) return QW_ECUDA;
    }
    return read_result(ctx, work);
}

int forward(qw_ctx& ctx, QvPrefill& work, QvMoeStream& moe_stream, int n, bool all, LogitCallback callback,
             void* user, qw_token_output& out, const QsaProbe* probe = nullptr, int nt_override = 0) {
    const auto stream = ctx.compute;
    const int cpu_threshold = nt_override != 0 ? nt_override : qw_prefill_cpu_threshold(ctx, n);
    const size_t bytes = n * sizeof(qw_token_input);
    if (cudaMemcpyAsync(work.rows, work.host_rows, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return QW_ECUDA;
    k_begin_prefill<<<1, 1, 0, stream>>>(ctx.dev);
    if (launch_status() != QW_OK) return QW_ECUDA;
    int status = qw_embed_rows(ctx, work.rows, work.residual, n);
    if (status != QW_OK) return status;
    for (int layer = 0; layer < QW_LAYERS; ++layer) {
        qw19::Range block("layer", layer);
        if (probe && probe->layer == layer) return probe_mixed(ctx, work, n, *probe);
        status = qw_prefill_stream_prefetch(ctx, moe_stream, layer + 1);
        if (status != QW_OK) return status;
        const bool is_qsa = layer % qsa_pool == qsa_pool - 1;
        if (is_qsa) {
            for (int offset = 0; offset < n; offset += prefill_attention_rows) {
                status = qsa_layer(ctx, work, layer, offset, n);
                if (status != QW_OK) {
                    std::fprintf(stderr, "prefill QSA layer=%d offset=%d rows=%d status=%d\n",
                                 layer, offset, n, status);
                    return status;
                }
            }
        }
        for (int first = 0; first < n; first += tile) {
            const int count = std::min(n - first, tile);
            auto* residual = work.residual + size_t(first) * residual_width;
            auto& d = *work.device;
            const bool probe_last = ctx.layer_probe && first + count == n;
            auto failure = [&](const char* phase) {
                std::fprintf(stderr, "prefill %s layer=%d first=%d rows=%d status=%d\n",
                             phase, layer, first, count, status);
                return status;
            };
            if (layer == 1) {
                qw19::Range ple("ple", first, count);
                status = qw_ple_rows(ctx, work.rows + first, residual, d.mixed[0], d.normalized[0],
                                       d.hit[0], d.gates[0], count);
                if (status != QW_OK) return failure("PLE");
            }
            if (!is_qsa) {
                status = hc(ctx, work, residual, 2 * layer, count);
                if (status != QW_OK) return failure("HC attention");
                if (probe_last && qw_probe_layer(ctx, layer, LayerProbe::AttentionInput, d.mixed[count - 1]) != QW_OK)
                    return QW_ECUDA;
                status = gdn_tile(ctx, work, residual, layer, count);
                if (status != QW_OK) return failure("attention");
            }
            status = hc(ctx, work, residual, 2 * layer + 1, count);
            if (status != QW_OK) return failure("HC FFN");
            if (probe_last && qw_probe_layer(ctx, layer, LayerProbe::ExpertInput, d.mixed[count - 1]) != QW_OK)
                return QW_ECUDA;
            status = qw_prefill_stream_save(ctx, moe_stream, first, d.mixed[0], d.write_gate[0], count);
            if (status != QW_OK) return failure("MoE");
        }
        status = qw_prefill_stream_layer(ctx, moe_stream, layer, work.residual, out.n_miss, cpu_threshold);
        if (status != QW_OK) {
            std::fprintf(stderr, "prefill expert streaming layer=%d status=%d\n", layer, status);
            return status;
        }
        if (ctx.layer_probe && qw_probe_layer(ctx, layer, LayerProbe::Residual,
            work.residual + size_t(n - 1) * residual_width) != QW_OK) return QW_ECUDA;
    }
    qw19::Range head_range("head");
    status = head(ctx, work, n, all, callback, user, out);
    if (status != QW_OK) return status;
    out.prefill_nt = static_cast<uint32_t>(cpu_threshold);
    k_position<<<1, 1, 0, stream>>>(ctx.dev, ctx.host_position + n);
    if (launch_status() != QW_OK || cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
    return QW_OK;
}
}

void qw_prefill_drop(qw_ctx& ctx) { delete ctx.prefill; }

void* qw_prefill_rollback_buffer(qw_ctx& ctx) { return ctx.prefill->rollback; }

void qw_prefill_publish_checkpoint(qw_ctx& ctx) {
    // Both full-size snapshots are allocated with the session. A failed save leaves
    // the previous anchor intact, and prefill can reuse the former anchor after publication.
    std::swap(ctx.checkpoint, ctx.prefill->rollback);
}

int qw_prefill_prepare(qw_ctx& ctx) {
    if (!qw19::available()) return QW_EINVAL;
    const int rows = static_cast<int>(std::min(ctx.config.capacity, ctx.config.prefill_chunk));
    auto work = QvPrefill::allocate(ctx.compute, rows, std::min(rows, batch_logit_tile), ctx.budget.checkpoint_bytes);
    if (!work) return QW_ENOMEM;
    ctx.prefill = work.release();
    return QW_OK;
}

int qw_prefill_layout_io(qw_ctx& ctx, int rows, uint8_t* tail, size_t bytes, size_t& used) {
    auto& work = *ctx.prefill;
    const size_t residual_bytes = size_t(rows) * residual_width * sizeof(float);
    const size_t row_bytes = size_t(rows) * sizeof(qw_token_input);
    const size_t logit_bytes = size_t(work.logit_capacity) * vocab * sizeof(float);
    used = residual_bytes + std::max(row_bytes, logit_bytes);
    if (bytes < used) return QW_ENOMEM;
    static_assert(residual_width * sizeof(float) % 256 == 0);
    work.residual = reinterpret_cast<float*>(tail);
    // PLE consumes input rows at layer 1. The head writes logits after the final layer.
    auto* io = tail + residual_bytes;
    work.rows = reinterpret_cast<qw_token_input*>(io);
    work.logits = reinterpret_cast<float*>(io);
    return QW_OK;
}

int qw_prefill_read_head(qw_ctx& ctx, void* out) {
    if (!ctx.prefill || ctx.state_dirty || ctx.host_position == 0 ||
        ctx.prefill->head_frontier != ctx.host_position) return QW_EINVAL;
    const auto& work = *ctx.prefill;
    return checked(cudaMemcpyAsync(out, work.device->mixed[work.last_head_col], width * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.compute));
}

int qw_capture_qsa_mixed(qw_ctx* ctx, int layer, const qw_qsa_mixed_input* request, float* mixed) {
    if (!ctx || !request || !request->tokens || !mixed || !ctx->published || !ctx->job || ctx->failed ||
        ctx->state_dirty || ctx->host_position != 0 || !qw_prefill_uses_jobs(ctx, request->rows) ||
        !ctx->prefill_job || !qw_prefill_job_idle(*ctx) || layer != qsa_pool - 1 ||
        uint32_t(request->rows) > std::min(ctx->config.capacity, ctx->config.prefill_chunk)) return QW_EINVAL;
    const int n = request->rows;
    for (int i = 0; i < n; ++i) {
        if (request->tokens[i].position != uint32_t(i) || request->tokens[i].token >= vocab) return QW_EINVAL;
    }
    if (!ctx->prefill || n > ctx->prefill->row_capacity) return QW_EINVAL;
    auto& work = *ctx->prefill;
    work.head_frontier = 0;
    std::memcpy(work.host_rows, request->tokens, size_t(n) * sizeof(qw_token_input));
    const int saved = qw_checkpoint_state(*ctx, QW_CHECKPOINT_SAVE, work.rollback);
    if (saved != QW_OK) {
        const int fenced = qw_sync_status(ctx->compute, saved);
        ctx->failed = fenced != QW_ENOMEM;
        return fenced;
    }
    qw_token_output ignored{};
    const QsaProbe probe{layer, mixed};
    ctx->state_dirty = true;
    QvMoeStream* moe_stream = nullptr;
    int status = qw_open_prefill_stream(*ctx, n, &moe_stream);
    if (status == QW_OK) status = forward(*ctx, work, *moe_stream, n, false, nullptr, nullptr, ignored, &probe);
    if (qw_close_prefill_stream(*ctx, moe_stream) != QW_OK) status = QW_ECUDA;
    if (qw_restore_state(*ctx, work.rollback) != QW_OK) ctx->failed = true;
    ctx->state_dirty = ctx->failed;
    return ctx->failed ? QW_ECUDA : status;
}

int qw_prefill_uses_jobs(const qw_ctx* ctx, int rows) {
    return ctx && ctx->prefill && ctx->prefill_stream && ctx->qsa_batch && rows > 0 &&
        rows <= ctx->prefill->row_capacity && uint32_t(rows) <= ctx->config.prefill_chunk && !ctx->capture_routes;
}

int qw_prefill(qw_ctx* ctx, const qw_token_input* rows, int n, int all_logits, LogitCallback callback,
                void* user, qw_token_output* out) {
    return qw_prefill_with_nt(ctx, rows, n, all_logits, 0, callback, user, out);
}

int qw_prefill_with_nt(qw_ctx* ctx, const qw_token_input* rows, int n, int all_logits,
                        int nt_override, LogitCallback callback, void* user, qw_token_output* out) {
    if (!ctx || !rows || !out || !ctx->published || !ctx->job || ctx->failed || ctx->state_dirty ||
        !qw_job_ready(*ctx) ||
        ctx->capture_routes || n < 1 || n > static_cast<int>(ctx->config.prefill_chunk) ||
        static_cast<uint32_t>(n) > ctx->config.capacity - ctx->host_position ||
        (all_logits != 0 && (all_logits != 1 || !callback)) ||
        (nt_override != 0 && (nt_override != 4 || (ctx->config.flags & QW_FLAG_PREFILL_NT))))
        return QW_EINVAL;
    if (!qw_prefill_uses_jobs(ctx, n) || !ctx->prefill_job || !qw_prefill_job_idle(*ctx))
        return QW_EINVAL;
    for (int i = 0; i < n; ++i) {
        if (rows[i].position != ctx->host_position + i || rows[i].token >= vocab) return QW_EINVAL;
    }
    qw19::Range batch("batch", static_cast<int>(ctx->host_position), n);
    const int logit_rows = all_logits ? std::min(n, batch_logit_tile) : 1;
    if (!ctx->prefill || n > ctx->prefill->row_capacity || logit_rows > ctx->prefill->logit_capacity ||
        !ctx->qsa_batch) return QW_EINVAL;
    auto& work = *ctx->prefill;
    work.head_frontier = 0;
    std::memcpy(work.host_rows, rows, n * sizeof(*rows));
    *out = {};
    qw19::Range checkpoint("checkpoint");
    const int saved = qw_checkpoint_state(*ctx, QW_CHECKPOINT_SAVE, work.rollback);
    checkpoint.close();
    if (saved != QW_OK) {
        const int fenced = qw_sync_status(ctx->compute, saved);
        ctx->failed = fenced != QW_ENOMEM;
        out->err = fenced;
        return fenced;
    }
    ctx->state_dirty = true;
    QvMoeStream* moe_stream = nullptr;
    int status = qw_open_prefill_stream(*ctx, n, &moe_stream);
    if (status == QW_OK)
        status = forward(*ctx, work, *moe_stream, n, all_logits != 0, callback, user, *out, nullptr, nt_override);
    if (qw_close_prefill_stream(*ctx, moe_stream) != QW_OK) status = QW_ECUDA;
    if (status == QW_OK) {
        batch.close();
        if (ctx->config.flags & QW_FLAG_PREFILL_TRACE) qw_emit_prefill_trace(*ctx, *moe_stream);
        ctx->host_position += n;
        work.head_frontier = ctx->host_position;
        ctx->state_dirty = false;
        return QW_OK;
    }
    if (qw_restore_state(*ctx, work.rollback) != QW_OK) ctx->failed = true;
    ctx->state_dirty = ctx->failed;
    *out = {};
    out->err = ctx->failed ? QW_ECUDA : status;
    return static_cast<int>(out->err);
}
