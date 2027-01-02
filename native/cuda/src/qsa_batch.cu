#include "profile_ranges.hpp"
#include "qsa_batch.cuh"
#include "c2.cuh"
#include "mmq.h"
#include "mmvq.h"

#include <cuda_bf16.h>
#include <memory>
#include <new>
#include <utility>

namespace {
constexpr int iq = qsa_index_heads * qsa_index;
constexpr int kv = qsa_kv_heads * qsa_head;
constexpr float score_scale = 0.0883883461f;

// One warp computes four heads for each of two rows. The group index varies
// across lanes. The shared pool tile is expanded once for all query rows.
template <int Rows>
__global__ void fused_scores(const float* __restrict__ q, const half* __restrict__ pool, float* __restrict__ out,
                             int rows, int groups, QvDev* dev) {
    static_assert(Rows == 16 && qsa_index_heads == 4 && qsa_index == 128);
    int start = dev->position;
    constexpr int width = Rows * 4;
    __shared__ float queries[8][width + 4], keys[8][132];
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int r0 = blockIdx.y * Rows, g0 = blockIdx.x * 128;
    if (g0 >= (start + min(r0 + Rows, rows)) / 4) return;
    float sums[Rows / 2][4] = {};
#pragma unroll 1
    for (int k = 0; k < 128; k += 8) {
        int g = g0 + t / 2, off = t % 2 * 4;
        float2 x{}, y{};
        if (g < groups) {
            auto v = reinterpret_cast<const half2*>(pool + g * 128 + k + off);
            x = __half22float2(v[0]);
            y = __half22float2(v[1]);
        }
        float4 a{};
        if (t < width * 2 && r0 * 4 + t / 2 < rows * 4)
            a = *reinterpret_cast<const float4*>(q + (r0 * 4 + t / 2) * 128 + k + off);
        __syncthreads();
        keys[off][t / 2] = x.x;
        keys[off + 1][t / 2] = x.y;
        keys[off + 2][t / 2] = y.x;
        keys[off + 3][t / 2] = y.y;
        if (t < width * 2) {
            queries[off][t / 2] = a.x;
            queries[off + 1][t / 2] = a.y;
            queries[off + 2][t / 2] = a.z;
            queries[off + 3][t / 2] = a.w;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int h = 0; h < Rows / 2; h++) {
                float v = queries[j][warp * 4 + h % 4 + (h / 4) * 32];
#pragma unroll
                for (int i = 0; i < 4; i++) sums[h][i] = __fmaf_rn(v, keys[j][lane + i * 32], sums[h][i]);
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < Rows / 8; rr++) {
        int r = r0 + warp + rr * 8, n = (start + r + 1) / 4;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int g = g0 + lane + i * 32;
            if (r < rows && n > qsa_top && g < n) {
                float score = 0;
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    float v = sums[rr * 4 + h][i];
                    if (!isfinite(v)) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
                    score = __fadd_rn(score, __fmul_rn(fmaxf(0.f, v), score_scale));
                }
                out[r * groups + g] = score;
            }
        }
    }
}
// The number of contiguous FP32 reductions affects rounding. The full tile
// uses six 293-element spans followed by 290 elements on both SM 8.6 and 8.9.
constexpr int slices(int n) {
    if (n > 192) return 7;
    if (n > 160) return 10;
    if (n > 128) return 6;
    if (n > 96) return 15;
    if (n > 64) return 10;
    return 15;
}

__global__ void index_partials(const __nv_bfloat16* w, const float* x, float* out, int n, int chunk) {
    static_assert(qsa_width == 2048 && iq == 512);
    int t = threadIdx.x, m = blockIdx.x * 64, r = blockIdx.y * 64;
    int base = blockIdx.z * chunk, end = min(2048, base + chunk);
    __shared__ float a[8][68], b[8][68];
    float acc[4][4] = {};
#pragma unroll 1
    for (int k = base; k < end; k += 8) {
        float u[2] = {}, v[2] = {};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int pos = k + t % 8, idx = t / 8 + i * 32;
            if (pos < end) {
                u[i] = __bfloat162float(w[(m + idx) * 2048 + pos]);
                if (r + idx < n) v[i] = x[(r + idx) * 2048 + pos];
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; i++) {
            a[t % 8][t / 8 + i * 32] = u[i];
            b[t % 8][t / 8 + i * 32] = v[i];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int l = 0; l < 4; l++) {
#pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[l][i] = __fmaf_rn(a[j][t % 16 + 16 * i], b[j][t / 16 + 16 * l], acc[l][i]);
            }
        }
    }
#pragma unroll
    for (int l = 0; l < 4; l++) {
        int row = r + t / 16 + l * 16;
        if (row < n)
            for (int i = 0; i < 4; i++) out[(blockIdx.z * n + row) * 512 + m + t % 16 + i * 16] = acc[l][i];
    }
}
__global__ void sum_partials(const float* tmp, float* dst, int n, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0;
    for (int j = 0; j < count; j++) v = __fadd_rn(v, tmp[j * n * 512 + t]);
    dst[t] = v;
}
// Narrow tails keep the same Ada FP32 reduction tree on Ampere. Even a
// one-ULP difference can exchange groups at the sparse selection boundary.
__global__ void index_single(const __nv_bfloat16* w, const float* x, float* dst) {
    int col = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float sum = 0;
    for (int k = lane; k < qsa_width; k += 32)
        sum = __fmaf_rn(__bfloat162float(w[col * qsa_width + k]), x[k], sum);
    for (int offset = 16; offset; offset /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    if (!lane) dst[col] = sum;
}

__global__ void index_narrow(const __nv_bfloat16* w, const float* x, float* tmp, int n, int chunk) {
    int col = blockIdx.x * 64 + threadIdx.x / 4, lane = threadIdx.x % 4;
    int base = blockIdx.z * chunk, end = min(base + chunk, qsa_width);
    int row = blockIdx.y;
    float sum = 0;
    for (int k = base + lane * 8; k < end; k += 32) {
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (k + j < end)
                sum = __fmaf_rn(__bfloat162float(w[col * qsa_width + k + j]), x[row * qsa_width + k + j], sum);
    }
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, 1, 4));
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, 2, 4));
    if (!lane) tmp[(blockIdx.z * n + row) * iq + col] = sum;
}

inline int split_projection(const __nv_bfloat16* w, const float* x, float* dst, float* tmp, int n,
                            cudaStream_t s) {
    int count = n <= 16 ? 9 : n <= 32 ? 11 : slices(n);
    if (n < 1 || n > qsa_projection_tile || count > qsa_max_splits) return QW_EINVAL;
    if (n == 1) {
        index_single<<<64, 256, 0, s>>>(w, x, dst);
        return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
    }
    int chunk = (qsa_width + count - 1) / count;
    if (n <= 32)
        index_narrow<<<dim3(8, n, count), 256, 0, s>>>(w, x, tmp, n, chunk);
    else
        index_partials<<<dim3(8, (n + 63) / 64, count), 256, 0, s>>>(w, x, tmp, n, chunk);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    sum_partials<<<n * 2, 256, 0, s>>>(tmp, dst, n, count);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

bool room(size_t bytes) {
    size_t free, total;
    return cudaMemGetInfo(&free, &total) == cudaSuccess && free >= QW_MIN_FREE_BYTES + bytes;
}

size_t row_bytes(int rows) {
    constexpr size_t words = 2 * qsa_values + iq + streams;
    return size_t(rows) * (words * sizeof(float) + qsa_index * sizeof(half));
}

size_t group_bytes(int groups) {
    return groups > qsa_top ? size_t(groups) * qsa_attention_tile * sizeof(float) : 0;
}
}

struct QsaBatch {
    float* diagnostic_rows{}, *diagnostic_groups{}, *group_memory{};
    float* session_rows{}, *session_groups{};
    float* query_gate{}, *index_query{}, *write_gate{};
    half* raw{};
    int diagnostic_row_capacity{}, diagnostic_group_capacity{}, session_row_capacity{};
    bool fail_next_allocation{};

    void bind(float* row_memory, int rows, float* groups) {
        query_gate = row_memory;
        index_query = row_memory ? query_gate + size_t(rows) * 2 * qsa_values : nullptr;
        write_gate = row_memory ? index_query + size_t(rows) * iq : nullptr;
        raw = row_memory ? reinterpret_cast<half*>(write_gate + size_t(rows) * streams) : nullptr;
        group_memory = groups;
    }

    ~QsaBatch() {
        if (diagnostic_rows) cudaFree(diagnostic_rows);
        if (diagnostic_groups) cudaFree(diagnostic_groups);
    }
};

int qw_qsa_batch_prepare(qw_ctx& ctx) {
    if (ctx.qsa_batch) return QW_OK;
    auto batch = std::unique_ptr<QsaBatch>(new (std::nothrow) QsaBatch{});
    if (!batch) return QW_ENOMEM;
    if (cudaStreamSynchronize(ctx.compute) != cudaSuccess) return QW_ECUDA;
    if (!room(0)) return QW_ENOMEM;
    ctx.qsa_batch = batch.release();
    return QW_OK;
}

int qw_qsa_batch_load(qw_ctx& ctx) {
    const int prepared = qw_qsa_batch_prepare(ctx);
    if (prepared != QW_OK) return prepared;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(ctx.compute) != cudaSuccess) return QW_ECUDA;
    return room(0) ? QW_OK : QW_ENOMEM;
}

void qw_qsa_batch_drop(qw_ctx& ctx) { delete ctx.qsa_batch; }

int qw_qsa_batch_reserve(qw_ctx& ctx, int rows, int groups) {
    if (!(ctx.config.flags & QW_FLAG_QSA_BATCH) || !ctx.qsa_batch) return QW_EINVAL;
    auto& work = *ctx.qsa_batch;
    if (rows > work.diagnostic_row_capacity) {
        const size_t bytes = row_bytes(rows);
        if (work.diagnostic_rows && cudaFree(work.diagnostic_rows) != cudaSuccess) return QW_ECUDA;
        work.diagnostic_rows = nullptr;
        work.diagnostic_row_capacity = 0;
        const int status = qw_cuda_status(cudaMalloc(&work.diagnostic_rows, bytes));
        if (status != QW_OK) return status;
        work.diagnostic_row_capacity = rows;
    }
    if (groups > qsa_top && groups > work.diagnostic_group_capacity) {
        const size_t bytes = group_bytes(groups);
        if (work.diagnostic_groups && cudaFree(work.diagnostic_groups) != cudaSuccess) return QW_ECUDA;
        work.diagnostic_groups = nullptr;
        work.diagnostic_group_capacity = 0;
        const int status = qw_cuda_status(cudaMalloc(&work.diagnostic_groups, bytes));
        if (status != QW_OK) return status;
        work.diagnostic_group_capacity = groups;
    }
    work.bind(work.diagnostic_rows, work.diagnostic_row_capacity, work.diagnostic_groups);
    return QW_OK;
}

size_t qw_qsa_batch_workspace_bytes(int rows, int groups) {
    return row_bytes(rows) + group_bytes(groups);
}

int qw_qsa_batch_bind(qw_ctx& ctx, int rows, int groups, uint8_t* workspace, size_t bytes) {
    if (!ctx.qsa_batch || !workspace || rows < 1 || groups < 0 ||
        bytes < qw_qsa_batch_workspace_bytes(rows, groups)) return QW_EINVAL;
    auto& work = *ctx.qsa_batch;
    work.session_rows = reinterpret_cast<float*>(workspace);
    work.session_groups = reinterpret_cast<float*>(workspace + row_bytes(rows));
    work.session_row_capacity = rows;
    work.bind(work.session_rows, rows, work.session_groups);
    return QW_OK;
}

int qw_test_prefill_allocation_failure(qw_ctx* ctx) {
    if (!ctx || !ctx->prefill || !ctx->qsa_batch || ctx->failed || ctx->state_dirty)
        return QW_EINVAL;
    ctx->qsa_batch->fail_next_allocation = true;
    return QW_OK;
}

void qw_qsa_batch_end_diagnostic(qw_ctx& ctx) {
    auto& work = *ctx.qsa_batch;
    work.bind(work.session_rows, work.session_row_capacity, work.session_groups);
}

int qw_qsa_batch_project(qw_ctx& ctx, QsaTile& tile, void* packed, const float* mixed, const float* write_gate,
                          int layer, int first, int rows) {
    auto& work = *ctx.qsa_batch;
    const auto stream = ctx.compute;
    const auto& weights = ctx.dense[layer + 1];
    QsaRows qsa{work.query_gate + size_t(first) * 2 * qsa_values, tile.keys, tile.values,
                work.index_query + size_t(first) * iq, tile.index_keys, tile.attention};
    if (write_gate && cudaMemcpyAsync(work.write_gate + size_t(first) * streams, write_gate,
                                     size_t(rows) * streams * sizeof(float), cudaMemcpyDeviceToDevice, stream) !=
        cudaSuccess) return QW_ECUDA;
    int status = qw_mmq_pack_decode_q8(mixed, packed, qsa_width, rows, stream);
    const auto project = [&](DenseRole role, float* out, int m) {
        return qw_mmq(GGML_TYPE_Q8_0, weights[role], packed, out, m, rows, qsa_width, stream);
    };
    if (status == QW_OK) status = project(QsaQ, qsa.query_gate, 2 * qsa_values);
    if (status == QW_OK) status = project(QsaK, qsa.key, kv);
    if (status == QW_OK) status = project(QsaV, qsa.value, kv);
    if (status == QW_OK) status = qw_qsa_project_input(ctx, mixed, tile.attention, rows);
    if (status == QW_OK) {
        if (std::exchange(work.fail_next_allocation, false)) return QW_ENOMEM;
        status = split_projection(static_cast<const __nv_bfloat16*>(weights[IndexQ]), tile.attention,
                                  qsa.index_query, tile.partials, rows, stream);
    }
    // Preserve the C4 FP32 reduction before rounding the shared F16 pool input.
    if (status == QW_OK) status = qw_gemv_bf16(weights[IndexK], tile.attention, qsa.index_key,
                                               qsa_width, qsa_index, rows, stream);
    if (status != QW_OK) return status;
    return qw_prepare_qsa_rows(ctx, qsa, layer, rows, work.raw + size_t(first) * qsa_index);
}

int qw_qsa_batch_pool(qw_ctx& ctx, int layer, int rows) {
    return qw_qsa_finish_pools(ctx, layer, ctx.qsa_batch->raw, rows);
}

int qw_qsa_batch_attend(qw_ctx& ctx, QsaTile& tile, void* packed, int layer, int first, int rows,
                         int visible, const float** write_gate) {
    auto& work = *ctx.qsa_batch;
    const auto stream = ctx.compute;
    const auto cache = qw_qsa_cache(ctx, layer);
    const QsaRows qsa{work.query_gate + size_t(first) * 2 * qsa_values, nullptr, nullptr,
                      work.index_query + size_t(first) * iq, nullptr, tile.attention};
    float* scores = nullptr;
    if (visible > qsa_top) {
        scores = work.group_memory;
        const dim3 grid((visible + 127) / 128, (rows + 15) / 16);
        qw19::Range scoring("qsa_score", visible, rows);
        fused_scores<16><<<grid, 256, 0, stream>>>(qsa.index_query, cache.pool, scores, rows, visible, ctx.dev);
        if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    }
    qw19::Range selection("qsa_select", visible, rows);
    qw_qsa_select(ctx.dev, tile.columns, scores, visible, layer / qsa_pool, rows, stream, true);
    selection.close();
    qw_qsa_attention_rows(ctx.dev, qsa, tile.columns, cache, rows, stream);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    const int status = qw_mmq_pack_decode_q8(tile.attention, packed, qsa_values, rows, stream);
    if (status != QW_OK) return status;
    if (write_gate) *write_gate = work.write_gate + size_t(first) * streams;
    return qw_mmq(GGML_TYPE_Q8_0, ctx.dense[layer + 1][QsaOut], packed,
                   tile.output, qsa_width, rows, qsa_values, stream);
}

// Test the prefill scoring kernel in isolation, without projections or model weights.
void qw_test_fused_scores(QvDev* dev, const QsaScratch* scratch, QsaCache cache,
                          float* scores, int groups, int rows, cudaStream_t stream) {
    const dim3 grid((groups + 127) / 128, (rows + 15) / 16);
    fused_scores<16><<<grid, 256, 0, stream>>>(scratch->index_query[0], cache.pool, scores, rows, groups, dev);
}
