#include "qsa_topk.cuh"
#include "c2.cuh"
#include "diagnostic.cuh"
#include "mmq.h"
#include "qsa_batch.cuh"

#include <algorithm>

namespace {
__global__ void check_topk(QvDev* dev, const float* score, int count, uint32_t* output) {
    __shared__ QsaTopK scratch;
    qsa_topk(score, count, scratch, dev);
    if (scratch.count == qsa_top && threadIdx.x < qsa_top) output[threadIdx.x] = scratch.output[threadIdx.x];
}

int topk(qw_ctx& ctx, int count, const void* input, void* output) {
    if (count < qsa_top || count > 32768 ||
        (count + qsa_top) * sizeof(float) > ctx.budget.scratch_bytes) return QW_EINVAL;
    auto* score = reinterpret_cast<float*>(ctx.scratch);
    auto* selected = reinterpret_cast<uint32_t*>(score + count);
    const auto stream = ctx.compute;
    if (cudaMemcpyAsync(score, input, count * sizeof(*score), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return QW_ECUDA;
    }
    check_topk<<<1, qsa_select_threads, 0, stream>>>(ctx.dev, score, count, selected);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    return cudaMemcpyAsync(output, selected, qsa_top * sizeof(*selected), cudaMemcpyDeviceToHost, stream)
        == cudaSuccess ? QW_OK : QW_ECUDA;
}

struct SequenceMemory {
    QsaTile* tile{};
    float* mixed{};
    void* packed{};

    ~SequenceMemory() {
        if (tile) cudaFree(tile);
        if (mixed) cudaFree(mixed);
        if (packed) cudaFree(packed);
    }
};

int sequence(qw_ctx& ctx, const qw_qsa_sequence& in, qw_qsa_sequence_observation& out, int layer, bool batch) {
    if (!ctx.dense_ready || ctx.host_position != 0 || !in.mixed || !out.output || !out.rows || !out.pool ||
        in.position < 0 || in.rows < 1 || in.position > 4096 || in.rows > 4096 - in.position ||
        uint32_t(in.position + in.rows) > ctx.config.capacity || layer < 0 || layer >= QW_LAYERS ||
        layer % qsa_pool != qsa_pool - 1 ||
        (batch && (!(ctx.config.flags & QW_FLAG_QSA_BATCH) || !ctx.qsa_batch))) return QW_EINVAL;
    const auto stream = ctx.compute;
    const auto cache = qw_qsa_cache(ctx, layer);
    const int groups = (in.position + in.rows) / qsa_pool;
    const auto position = [&](int first) {
        const uint32_t where = in.position + first;
        return cudaMemcpyAsync(&ctx.dev->position, &where, sizeof(where), cudaMemcpyHostToDevice, stream) == cudaSuccess;
    };
    const auto upload = [&](float* mixed, int first, int rows) {
        return cudaMemcpyAsync(mixed, in.mixed + size_t(first) * qsa_width, size_t(rows) * qsa_width * sizeof(float),
                               cudaMemcpyHostToDevice, stream) == cudaSuccess;
    };
    const auto observe = [&](const float* output, const QsaColumn* column, int first, int rows) {
        if (cudaMemcpyAsync(out.output + size_t(first) * qsa_width, output, size_t(rows) * qsa_width * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        const int sparse = std::max(0, qsa_rows - in.position - first);
        if (sparse >= rows) return true;
        constexpr size_t bytes = qsa_rows * sizeof(uint32_t);
        return cudaMemcpy2DAsync(out.rows + size_t(first + sparse) * qsa_rows, bytes, column[sparse].rows,
                                 sizeof(QsaColumn), bytes, rows - sparse, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    };
    SequenceMemory memory;
    const auto run = [&]() -> int {
        if (batch) {
            const size_t bytes = qw_mmq_packed_bytes(qsa_width, qsa_projection_tile);
            if (cudaMalloc(&memory.tile, sizeof(QsaTile)) != cudaSuccess ||
                cudaMalloc(&memory.mixed, qsa_projection_tile * qsa_width * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&memory.packed, bytes) != cudaSuccess) return QW_ENOMEM;
            int status = qw_qsa_batch_reserve(ctx, in.rows, groups);
            if (status != QW_OK) return status;
            auto& tile = *memory.tile;
            for (int first = 0; first < in.rows; first += qsa_projection_tile) {
                const int count = std::min(qsa_projection_tile, in.rows - first);
                if (!position(first) || !upload(memory.mixed, first, count)) return QW_ECUDA;
                status = qw_qsa_batch_project(ctx, tile, memory.packed, memory.mixed, nullptr, layer, first, count);
                if (status != QW_OK) return status;
            }
            if (!position(0)) return QW_ECUDA;
            status = qw_qsa_batch_pool(ctx, layer, in.rows);
            if (status != QW_OK) return status;
            for (int first = 0; first < in.rows; first += qsa_attention_tile) {
                const int count = std::min(qsa_attention_tile, in.rows - first);
                const int visible = (in.position + first + count) / qsa_pool;
                if (!position(first)) return QW_ECUDA;
                status = qw_qsa_batch_attend(ctx, tile, memory.packed, layer, first, count, visible, nullptr);
                if (status != QW_OK) return status;
                if (!observe(tile.output, tile.columns, first, count)) return QW_ECUDA;
            }
        } else {
            const size_t score_words = ctx.config.capacity / qsa_pool;
            if (sizeof(QsaScratch) + sizeof(QsaColumn) + (score_words + qsa_width) * sizeof(float) >
                ctx.budget.scratch_bytes) return QW_EINVAL;
            auto* scratch = reinterpret_cast<QsaScratch*>(ctx.scratch);
            auto* column = reinterpret_cast<QsaColumn*>(scratch + 1);
            auto* scores = reinterpret_cast<float*>(column + 1);
            auto* mixed = scores + score_words;
            for (int first = 0; first < in.rows; ++first) {
                if (!position(first) || !upload(mixed, first, 1)) return QW_ECUDA;
                const int status = qw_launch_qsa(ctx, scratch, mixed, layer, 1);
                if (status != QW_OK) return status;
                if (!observe(scratch->output[0], column, first, 1)) return QW_ECUDA;
                if (out.scores && in.position + first >= qsa_rows &&
                    cudaMemcpyAsync(out.scores + size_t(first) * score_words, scores,
                                    size_t(in.position + first + 1) / qsa_pool * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) return QW_ECUDA;
                if (out.attention && cudaMemcpyAsync(out.attention + size_t(first) * qsa_values,
                    scratch->attention[0], sizeof(scratch->attention[0]), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                    return QW_ECUDA;
            }
        }
        if (cudaMemcpyAsync(out.pool, cache.pool, size_t(groups) * qsa_index * sizeof(half),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(out.tail, cache.tail, sizeof(out.tail), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return QW_ECUDA;
        return QW_OK;
    };
    const int status = run();
    uint32_t error = QW_OK;
    const bool copied = cudaMemcpyAsync(&error, &ctx.dev->err, sizeof(error), cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    const auto fenced = cudaStreamSynchronize(stream);
    if (batch) qw_qsa_batch_end_diagnostic(ctx);
    if (fenced != cudaSuccess || !copied) return QW_ECUDA;
    return status == QW_OK ? static_cast<int>(error) : status;
}
}

int qw_qsa_op(qw_ctx* ctx, int op, int layer, const void* input, void* output) {
    if (!ctx || !input || !output || ctx->failed) return QW_EINVAL;
    if (op == QW_OP_QSA_CAPTURE_MIXED) {
        return qw_capture_qsa_mixed(ctx, layer, static_cast<const qw_qsa_mixed_input*>(input),
                                     static_cast<float*>(output));
    }
    const auto stream = ctx->compute;
    const auto copy_out = [&](void* host, const void* device, size_t bytes) {
        return cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    };
    if (cudaMemsetAsync(&ctx->dev->err, 0, sizeof(ctx->dev->err), stream) != cudaSuccess) return QW_ECUDA;
    if (op == QW_OP_QSA_PREFILL_SCALAR || op == QW_OP_QSA_PREFILL_BATCH) {
        return sequence(*ctx, *static_cast<const qw_qsa_sequence*>(input),
                         *static_cast<qw_qsa_sequence_observation*>(output), layer, op == QW_OP_QSA_PREFILL_BATCH);
    }
    const int groups = ctx->config.capacity / qsa_pool;
    int status;
    if (op == QW_OP_QSA_TOPK) {
        status = topk(*ctx, layer, input, output);
    } else {
        constexpr int scatter_words = 4 * qsa_width + 4;
        const size_t bytes = sizeof(QsaScratch) + sizeof(QsaColumn) + (groups + scatter_words + qsa_width) * sizeof(float);
        const auto& in = *static_cast<const qw_qsa_input*>(input);
        if (!ctx->dense_ready || layer < 0 || layer >= QW_LAYERS || layer % qsa_pool != qsa_pool - 1 ||
            in.position >= ctx->config.capacity || bytes > ctx->budget.scratch_bytes ||
            (op == QW_OP_QSA_OBSERVE && groups > 1024)) return QW_EINVAL;
        if (op == QW_OP_QSA_POOL_INSPECT) {
            auto* out = static_cast<qw_qsa_pool_observation*>(output);
            const auto cache = qw_qsa_cache(*ctx, layer);
            const bool copied = copy_out(out->pool, cache.pool + in.position / qsa_pool * qsa_index, sizeof(out->pool))
                && copy_out(out->tail, cache.tail, sizeof(out->tail));
            return cudaStreamSynchronize(stream) == cudaSuccess && copied ? QW_OK : QW_ECUDA;
        }
        auto* s = reinterpret_cast<QsaScratch*>(ctx->scratch);
        auto* work = reinterpret_cast<QsaColumn*>(s + 1);
        auto* scores = reinterpret_cast<float*>(work + 1);
        float* mixed = scores + groups;
        float* scatter = mixed + qsa_width;
        if (cudaMemcpyAsync(&ctx->dev->position, &in.position, sizeof(in.position), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(mixed, in.mixed, sizeof(in.mixed), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            cudaStreamSynchronize(stream);
            return QW_ECUDA;
        }
        half* raw = op == QW_OP_QSA_POOL_ONE ? s->raw_index[0] : nullptr;
        const auto step = [&] { return qw_launch_qsa(*ctx, s, mixed, layer, 1, raw); };
        if (op == QW_OP_QSA_TIMING) {
            if (cudaMemsetAsync(scatter, 0, scatter_words * sizeof(float), stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
            status = qw_time_graph(stream, [&] {
                const int call = step();
                return call == QW_OK
                    ? qw_launch_hc_post(*ctx, scatter, s->output[0], scatter + 4 * qsa_width, 1) : call;
            }, *static_cast<float*>(output), 600);
        } else {
            status = step();
            if (status == QW_OK && op == QW_OP_QSA_OBSERVE) {
                auto* out = static_cast<qw_qsa_observation*>(output);
                const auto cache = qw_qsa_cache(*ctx, layer);
                const size_t offset = in.position * qsa_kv_blocks;
                const bool copies = copy_out(out->output, s->output[0], sizeof(out->output))
                    && copy_out(out->attention, s->attention[0], sizeof(out->attention))
                    && copy_out(out->key, cache.k + offset, sizeof(out->key))
                    && copy_out(out->value, cache.v + offset, sizeof(out->value))
                    && copy_out(out->rows, work->rows, sizeof(out->rows))
                    && copy_out(&out->count, &work->count, sizeof(out->count))
                    && copy_out(&out->contiguous, &work->contiguous, sizeof(out->contiguous))
                    && copy_out(out->scores, scores, groups * sizeof(float));
                if (!copies) status = QW_ECUDA;
            } else if (status == QW_OK && !copy_out(output, s->output[0], sizeof(s->output[0]))) {
                status = QW_ECUDA;
            }
        }
    }
    uint32_t err = 0;
    if (status == QW_OK && !copy_out(&err, &ctx->dev->err, sizeof(err))) status = QW_ECUDA;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
    return status == QW_OK ? static_cast<int>(err) : status;
}
int qw_test_runtime_allocation_failure(qw_ctx* ctx, int point) {
    if (!ctx || ctx->failed || ctx->state_dirty ||
        point < QW_TEST_ALLOC_GRAPH || point > QW_TEST_ALLOC_WINDOW_EVENT) return QW_EINVAL;
    ctx->test_cuda_failure_point = point;
    return QW_OK;
}

int qw_test_allocation_error() {
    // This diagnostic request exceeds the test device's entire addressable memory.
    void* unused = nullptr;
    const auto error = cudaMalloc(&unused, size_t{1} << 40);
    if (error == cudaSuccess) cudaFree(unused);
    if (error != cudaErrorMemoryAllocation || cudaPeekAtLastError() != error) return QW_EFAILED;
    return qw_cuda_status(error);
}
