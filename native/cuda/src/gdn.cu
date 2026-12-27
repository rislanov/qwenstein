#include "gdn.cuh"
#include "diagnostic.cuh"
#include "c2.cuh"
#include "mmvq.h"
#include "q8_encode.cuh"

namespace {
constexpr int key_heads = 16;
constexpr int ring_slots = gdn_ring_slots;
constexpr int heads_per_warp_rows = 4;
constexpr int warp = 32;
constexpr size_t matrix_words = gdn_heads * gdn_head_width * gdn_head_width;
constexpr float inv_sqrt_head = 0.0883883461f;

__device__ float logistic(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float sum128(float x, float* shared) {
    x = warp_reduce_sum<warp>(x);
    const int tid = threadIdx.x;
    if (tid % warp == 0) shared[tid / warp] = x;
    __syncthreads();
    const float sum = (shared[0] + shared[1]) + (shared[2] + shared[3]);
    __syncthreads();
    return sum;
}

__global__ void k_gdn_conv(const float* taps, float* ring, GdnScratch* s, const QvDev* dev,
                           int recurrent_layer, int k) {
    __shared__ float sums[4];
    const int channel = blockIdx.x * gdn_head_width + threadIdx.x;
    const float4 coef = reinterpret_cast<const float4*>(taps)[channel];
    uint32_t oldest = dev->gdn_oldest[recurrent_layer];
    for (int col = 0; col < k; ++col) {
        const int t0 = oldest * gdn_qkv + channel;
        const int t1 = (oldest + 1) % ring_slots * gdn_qkv + channel;
        const int t2 = (oldest + 2) % ring_slots * gdn_qkv + channel;
        const float raw = s->qkvz[col][channel];
        float value = __fmul_rn(coef.x, ring[t0]);
        value += __fmul_rn(coef.y, ring[t1]);
        value += __fmul_rn(coef.z, ring[t2]);
        value += __fmul_rn(coef.w, raw);
        value *= logistic(value);
        if (blockIdx.x < 2 * key_heads) {
            const float sum = sum128(__fmul_rn(value, value), sums);
            const float scale = 1.0f / sqrtf(sum / gdn_head_width + 1e-6f / gdn_head_width);
            value = (value * scale) * inv_sqrt_head;
        }
        s->filtered[col][channel] = value;
        ring[t0] = raw;
        oldest = (oldest + 1) % ring_slots;
    }
}

__device__ float dot4(float4 a, float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

template<bool chunk_one = false, bool banked = false>
__global__ void k_gdn_step(float* matrix, const float* bias, const float* coeff,
                           GdnScratch* s, QvDev* dev, int recurrent_layer, int k, float* shadow) {
    float* destination = matrix;
    if constexpr (banked) {
        const bool bank = dev->gdn_bank != 0;
        destination = (bank ^ (dev->window_tentative != 0)) ? shadow : matrix;
        matrix = bank ? shadow : matrix;
    }
    const int h = blockIdx.y;
    const int kh = h % key_heads;
    const int lane = threadIdx.x % warp;
    const int w = threadIdx.x / warp;
    const int base_row = blockIdx.x * 32 + w * heads_per_warp_rows;
    float4* rows = reinterpret_cast<float4*>(matrix + (h * gdn_head_width + base_row) * gdn_head_width);
    float4 x[heads_per_warp_rows];
    for (int j = 0; j < heads_per_warp_rows; ++j) x[j] = rows[j * warp + lane];
    for (int col = 0; col < k; ++col) {
        const float alpha = s->beta_alpha[col][gdn_heads + h] + bias[h];
        const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
        const float decay = expf(softplus * coeff[h]);
        const float beta = logistic(s->beta_alpha[col][h]);
        const float* filtered = s->filtered[col];
        const auto query = reinterpret_cast<const float4*>(filtered + kh * gdn_head_width)[lane];
        const auto key = reinterpret_cast<const float4*>(filtered + (key_heads + kh) * gdn_head_width)[lane];
        const float* v = filtered + (2 * key_heads + h) * gdn_head_width;
        float key_query = 0.0f;
        if constexpr (chunk_one) key_query = warp_reduce_sum<warp, true>(dot4(key, query));
        for (int j = 0; j < heads_per_warp_rows; ++j) {
            auto& row = x[j];
            float old_query = 0.0f;
            if constexpr (chunk_one) old_query = warp_reduce_sum<warp, true>(dot4(row, query));
            row.x *= decay;
            row.y *= decay;
            row.z *= decay;
            row.w *= decay;
            const float p = warp_reduce_sum<warp>(dot4(row, key));
            const float residual = (v[base_row + j] - p) * beta;
            row.x = fmaf(key.x, residual, row.x);
            row.y = fmaf(key.y, residual, row.y);
            row.z = fmaf(key.z, residual, row.z);
            row.w = fmaf(key.w, residual, row.w);
            float out;
            if constexpr (chunk_one) {
                out = (decay * old_query + key_query * residual) * inv_sqrt_head;
            } else {
                out = warp_reduce_sum<warp, true>(dot4(row, query)) * inv_sqrt_head;
            }
            if (lane == 0) s->core[col][h * gdn_head_width + base_row + j] = out;
        }
    }
    auto* updated = reinterpret_cast<float4*>(destination + (h * gdn_head_width + base_row) * gdn_head_width);
    for (int j = 0; j < heads_per_warp_rows; ++j) updated[j * warp + lane] = x[j];
    if (blockIdx.x == 0 && h == 0 && threadIdx.x == 0) {
        dev->gdn_oldest[recurrent_layer] = (dev->gdn_oldest[recurrent_layer] + k) % ring_slots;
    }
}

__global__ void k_gdn_finish(const float* norm, GdnScratch* s, QvDev* dev) {
    __shared__ float sums[4];
    const int col = blockIdx.y;
    const int lane = threadIdx.x;
    const int i = blockIdx.x * gdn_head_width + lane;
    const float value = s->core[col][i];
    const float squares = sum128(__fmul_rn(value, value), sums);
    const float scale = 1.0f / sqrtf(squares / gdn_head_width + 1e-6f);
    const float result = (value * scale * norm[lane]) * logistic(s->qkvz[col][gdn_qkv + i]);
    if (!isfinite(result)) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
    s->activated[col][i] = isfinite(result) ? result : 0.0f;
}

__global__ void k_gdn_pack(const float* input, block_q8_1* packed, int words, QvDev* dev) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto q = qw_encode_q8_0(i < words ? input[i] : 0.0f);
    auto& block = packed[i / QK8_1];
    const int lane = i % QK8_1;
    if (lane == 0) {
        // The pinned Q8_0 dot reads only the low scale and the codes.
        block.ds = __halves2half2(q.scale, __float2half_rn(0.0f));
        if (!q.valid) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
    }
    block.qs[lane] = q.code;
}

int pack(qw_ctx& ctx, GdnScratch* s, const float* input, int width, int k, int ncols) {
    constexpr int threads = 128;
    k_gdn_pack<<<width * ncols / threads, threads, 0, ctx.compute>>>(input, s->packed, width * k, ctx.dev);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int q8_project(qw_ctx& ctx, const void* weight, const block_q8_1* input, float* out, int k, int m, int ncols) {
    return qw_mmvq_q8(weight, k / QK8_0 * sizeof(block_q8_0), input, out, k, m, ncols,
                       ctx.compute, ctx.suffix_decode_math);
}
}

template<bool chunk_one>
int launch_gdn(qw_ctx& ctx, GdnScratch* s, const float* mixed, int layer, int k) {
    if (layer < 0 || layer >= QW_LAYERS || layer % 4 == 3 || k < 1 || k > gdn_columns) return QW_EINVAL;
    const auto& weights = ctx.dense[layer + 1];
    const int ncols = k == 1 ? 1 : gdn_columns;
    const int projection_cols = ctx.suffix_decode_math ? k : ncols;
    int status = pack(ctx, s, mixed, gdn_width, k, ncols);
    if (status != QW_OK) return status;
    status = q8_project(ctx, weights[GdnQkvGate], s->packed, &s->qkvz[0][0], gdn_width, gdn_qkv + gdn_values, projection_cols);
    if (status != QW_OK) return status;
    status = q8_project(ctx, weights[GdnBetaAlpha], s->packed, &s->beta_alpha[0][0], gdn_width, 2 * gdn_heads, projection_cols);
    if (status != QW_OK) return status;

    // QSA occupies every fourth trunk layer. State matrices precede all rings.
    const int recurrent = layer - layer / 4;
    float* matrix = static_cast<float*>(ctx.gdn) + recurrent * matrix_words;
    float* ring = qw_gdn_ring(ctx) + recurrent * ring_slots * gdn_qkv;
    k_gdn_conv<<<gdn_qkv / gdn_head_width, gdn_head_width, 0, ctx.compute>>>(
        static_cast<const float*>(weights[GdnConv]), ring, s, ctx.dev, recurrent, k);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    const auto* dt = static_cast<const float*>(weights[GdnDt]);
    const auto* a = static_cast<const float*>(weights[GdnA]);
    if (ctx.gdn_shadow) {
        k_gdn_step<chunk_one, true><<<dim3(4, gdn_heads), 256, 0, ctx.compute>>>(matrix,
            dt, a, s, ctx.dev, recurrent, k, ctx.gdn_shadow + recurrent * matrix_words);
    } else {
        k_gdn_step<chunk_one><<<dim3(4, gdn_heads), 256, 0, ctx.compute>>>(matrix,
            dt, a, s, ctx.dev, recurrent, k, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    k_gdn_finish<<<dim3(gdn_heads, k), gdn_head_width, 0, ctx.compute>>>(
        static_cast<const float*>(weights[GdnNorm]), s, ctx.dev);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    status = pack(ctx, s, &s->activated[0][0], gdn_values, k, ncols);
    if (status != QW_OK) return status;
    return q8_project(ctx, weights[GdnOut], s->packed, &s->output[0][0], gdn_values, gdn_width, projection_cols);
}

int qw_launch_gdn(qw_ctx& ctx, GdnScratch* s, const float* mixed, int layer, int k) {
    return launch_gdn<false>(ctx, s, mixed, layer, k);
}

int qw_launch_gdn_scan_raw(qw_ctx& ctx, GdnScratch* s, const float* qkvz, const float* beta_alpha,
                            int layer, float* core) {
    const auto stream = ctx.compute;
    if (cudaMemcpyAsync(s->qkvz[0], qkvz, sizeof(s->qkvz[0]), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(s->beta_alpha[0], beta_alpha, sizeof(s->beta_alpha[0]), cudaMemcpyDeviceToDevice, stream) !=
            cudaSuccess) return QW_ECUDA;
    const int recurrent = layer - layer / 4;
    float* matrix = qw_active_gdn(ctx) + recurrent * matrix_words;
    float* ring = qw_gdn_ring(ctx) + recurrent * ring_slots * gdn_qkv;
    const auto& weights = ctx.dense[layer + 1];
    k_gdn_conv<<<gdn_qkv / gdn_head_width, gdn_head_width, 0, stream>>>(
        static_cast<const float*>(weights[GdnConv]), ring, s, ctx.dev, recurrent, 1);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    k_gdn_step<false><<<dim3(4, gdn_heads), 256, 0, stream>>>(matrix, static_cast<const float*>(weights[GdnDt]),
        static_cast<const float*>(weights[GdnA]), s, ctx.dev, recurrent, 1, nullptr);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(core, s->core[0], sizeof(s->core[0]), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return QW_ECUDA;
    }
    return QW_OK;
}

int qw_gdn_op(qw_ctx* ctx, int op, int layer, const void* input, void* output) {
    if (!ctx || !input || !output || !ctx->dense_ready || ctx->failed ||
        ctx->budget.scratch_bytes < sizeof(GdnScratch) ||
        layer < 0 || layer >= QW_LAYERS || layer % 4 == 3) return QW_EINVAL;
    auto* s = reinterpret_cast<GdnScratch*>(ctx->scratch);
    const auto stream = ctx->compute;
    if (op == QW_OP_GDN_CHUNK_COMPARE) {
        return qw_gdn_chunk_compare(*ctx, layer, *static_cast<const qw_gdn_chunk_input*>(input),
                                     *static_cast<qw_gdn_chunk_observation*>(output));
    }
    if (op == QW_OP_GDN_DUMP) {
        auto* result = static_cast<qw_gdn_observation*>(output);
        const int recurrent = layer - layer / 4;
        const auto copy = [&](void* host, const void* device, size_t bytes) {
            return cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        };
        const bool ok = copy(result->qkvz, s->qkvz[0], sizeof(result->qkvz)) &&
            copy(result->beta_alpha, s->beta_alpha[0], sizeof(result->beta_alpha)) &&
            copy(result->filtered, s->filtered[0], sizeof(result->filtered)) &&
            copy(result->core, s->core[0], sizeof(result->core)) &&
            copy(result->activated, s->activated[0], sizeof(result->activated)) &&
            copy(result->first_matrix_row, qw_active_gdn(*ctx) + recurrent * matrix_words,
                 sizeof(result->first_matrix_row)) &&
            copy(&result->oldest, &ctx->dev->gdn_oldest[recurrent], sizeof(result->oldest));
        return cudaStreamSynchronize(stream) == cudaSuccess && ok ? QW_OK : QW_ECUDA;
    }
    if (cudaMemsetAsync(&ctx->dev->err, 0, sizeof(ctx->dev->err), stream) != cudaSuccess ||
        cudaMemcpyAsync(s->mixed[0], input, sizeof(s->mixed[0]), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaStreamSynchronize(stream);
        return QW_ECUDA;
    }
    const auto step = [&] { return qw_launch_gdn(*ctx, s, s->mixed[0], layer, 1); };
    int status;
    if (op == QW_OP_GDN_PACK) {
        status = pack(*ctx, s, s->mixed[0], gdn_width, 1, 1);
        if (status == QW_OK &&
            cudaMemcpyAsync(output, s->packed, gdn_width / QK8_1 * sizeof(block_q8_1),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) status = QW_ECUDA;
    } else if (op == QW_OP_GDN_TIMING) {
        if (cudaMemsetAsync(s->diagnostic_residual, 0, sizeof(s->diagnostic_residual), stream) != cudaSuccess ||
            cudaMemsetAsync(s->diagnostic_write_gate, 0, sizeof(s->diagnostic_write_gate), stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
        status = qw_time_graph(stream, [&] {
            const int launched = step();
            return launched == QW_OK
                ? qw_launch_hc_post(*ctx, s->diagnostic_residual, s->output[0], s->diagnostic_write_gate, 1)
                : launched;
        }, *static_cast<float*>(output), 600);
    } else {
        status = op == QW_OP_GDN_CHUNK_ONE ? launch_gdn<true>(*ctx, s, s->mixed[0], layer, 1) : step();
        if (status == QW_OK && cudaMemcpyAsync(output, s->output[0], sizeof(s->output[0]),
                                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) status = QW_ECUDA;
    }
    uint32_t device_err = 0;
    if (status == QW_OK &&
        cudaMemcpyAsync(&device_err, &ctx->dev->err, sizeof(device_err), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        status = QW_ECUDA;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
    return status != QW_OK ? status : static_cast<int>(device_err);
}
