#include "qsa.cuh"
#include "mmvq.h"
#include "q8_encode.cuh"

namespace {
constexpr int threads = 256;
constexpr int rope_pairs = 32;

__global__ void k_qsa_index_input(const float* mixed, float* indexed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    indexed[i] = __bfloat162float(__float2bfloat16_rn(mixed[i]));
}

__device__ void qsa_rope(uint32_t position, float2* rotations) {
    const float ratio = powf(10000000.0f, -2.0f / (2 * rope_pairs));
    float phase = static_cast<float>(position);
    for (int i = 0; i < rope_pairs; ++i) {
        sincosf(phase, &rotations[i].x, &rotations[i].y);
        phase = __fmul_rn(phase, ratio);
    }
}

template<int Width>
__device__ float normalize_rotate(float value, const float* weight, uint32_t position,
                                  float* row, float2* rotations, double* sums) {
    const int lane = threadIdx.x;
    double square = lane < Width ? static_cast<double>(__fmul_rn(value, value)) : 0.0;
    for (int stride = 16; stride != 0; stride /= 2) {
        square += __shfl_down_sync(0xffffffffu, square, stride);
    }
    if (lane % 32 == 0) sums[lane / 32] = square;
    if (lane == 0) qsa_rope(position, rotations);
    __syncthreads();
    double sum = 0.0;
    for (int i = 0; i < Width / 32; ++i) sum += sums[i];
    const float inverse = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(sum / Width) + 1e-6f));
    const float norm = lane < Width ? __fmul_rn(__fmul_rn(value, inverse), weight[lane]) : 0.0f;
    if (lane < 2 * rope_pairs) row[lane] = norm;
    __syncthreads();
    if (lane < 2 * rope_pairs) {
        const int pair = lane % rope_pairs;
        const float a = row[pair];
        const float b = row[pair + rope_pairs];
        const float2 sc = rotations[pair];
        return lane < rope_pairs
            ? __fsub_rn(__fmul_rn(a, sc.y), __fmul_rn(b, sc.x))
            : __fadd_rn(__fmul_rn(a, sc.x), __fmul_rn(b, sc.y));
    }
    return norm;
}

__device__ void encode_kv(block_q8_0* packed, float value, const int lane, QvDev* dev) {
    const auto q = qw_encode_q8_0(value);
    auto& block = packed[lane / QK8_0];
    if (lane % QK8_0 == 0) {
        block.d = q.scale;
        if (!q.valid) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
    }
    block.qs[lane % QK8_0] = q.code;
}

__device__ half pack_index(float value, QvDev* dev) {
    if (!isfinite(value) || fabsf(value) >= 65520.0f) {
        atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
        return __float2half_rn(0.0f);
    }
    return __float2half_rn(value);
}

template<bool batch, bool cache_only = false>
__global__ void k_qsa_prep(QvDev* dev, QsaRows s, QsaCache cache, int columns, half* raw,
                           const float* q_norm, const float* k_norm, const float* iq_norm,
                           const float* ik_norm) {
    __shared__ bool enabled;
    if (threadIdx.x == 0) enabled = dev->err == QW_OK;
    __syncthreads();
    if (!enabled) return;
    __shared__ float row[2 * rope_pairs];
    __shared__ float2 rotations[rope_pairs];
    __shared__ double sums[threads / 32];
    const int block = cache_only
        ? (blockIdx.x < qsa_kv_heads ? qsa_q_heads + blockIdx.x : qsa_q_heads + qsa_kv_heads + qsa_index_heads)
        : blockIdx.x;
    const int col = blockIdx.y;
    const int lane = threadIdx.x;
    const uint32_t position = dev->position + col;
    if (block < qsa_q_heads) {
        float* q = s.query_gate + col * 2 * qsa_values + block * 2 * qsa_head;
        q[lane] = normalize_rotate<qsa_head>(q[lane], q_norm, position, row, rotations, sums);
    } else if (block < qsa_q_heads + qsa_kv_heads) {
        const int group = block - qsa_q_heads;
        const int offset = (col * qsa_kv_heads + group) * qsa_head + lane;
        const float key = normalize_rotate<qsa_head>(s.key[offset], k_norm, position, row, rotations, sums);
        const size_t base = position * qsa_kv_blocks + group * qsa_row_blocks;
        encode_kv(cache.k + base, key, lane, dev);
        encode_kv(cache.v + base, s.value[offset], lane, dev);
    } else if (block < qsa_q_heads + qsa_kv_heads + qsa_index_heads) {
        float* q = s.index_query + (col * qsa_index_heads + block - qsa_q_heads - qsa_kv_heads) * qsa_index;
        const float value = lane < qsa_index ? q[lane] : 0.0f;
        const float normalized = normalize_rotate<qsa_index>(value, iq_norm, position, row, rotations, sums);
        if (lane < qsa_index) q[lane] = normalized;
    } else if constexpr (batch) {
        if (lane < qsa_index) raw[col * qsa_index + lane] = pack_index(s.index_key[col * qsa_index + lane], dev);
    } else if (col == 0) {
        for (int i = 0; i < columns; ++i) {
            const uint32_t p = position + i;
            const int offset = p % qsa_pool;
            if (offset != qsa_pool - 1) {
                if (lane < qsa_index) {
                    cache.tail[offset * qsa_index + lane] = pack_index(s.index_key[i * qsa_index + lane], dev);
                }
            } else {
                float mean = 0.0f;
                if (lane < qsa_index) {
                    mean = __half2float(cache.tail[lane]) + __half2float(cache.tail[qsa_index + lane])
                         + __half2float(cache.tail[2 * qsa_index + lane])
                         + __half2float(pack_index(s.index_key[i * qsa_index + lane], dev));
                }
                const float key = normalize_rotate<qsa_index>(mean * 0.25f, ik_norm,
                    p - (qsa_pool - 1), row, rotations, sums);
                if (lane < qsa_index) cache.pool[(p / qsa_pool) * qsa_index + lane] = pack_index(key, dev);
                __syncthreads();
            }
        }
    }
}

__global__ void k_qsa_pool_batch(QvDev* dev, const half* raw, QsaCache cache, int n, const float* norm) {
    if (dev->err != QW_OK) return;
    const int start = static_cast<int>(dev->position);
    const int group = start / qsa_pool + blockIdx.x;
    const int first = group * qsa_pool;
    if (first + qsa_pool > start + n) return;
    __shared__ float row[2 * rope_pairs];
    __shared__ float2 rotations[rope_pairs];
    __shared__ double sums[threads / 32];
    const int i = threadIdx.x;
    float mean = 0.0f;
    if (i < qsa_index) {
        const auto key = [&](int p) {
            return __half2float(p < start ? cache.tail[(p % qsa_pool) * qsa_index + i]
                                         : raw[(p - start) * qsa_index + i]);
        };
        mean = (key(first) + key(first + 1) + key(first + 2) + key(first + 3)) * 0.25f;
    }
    const float value = normalize_rotate<qsa_index>(mean, norm, first, row, rotations, sums);
    if (i < qsa_index) cache.pool[group * qsa_index + i] = pack_index(value, dev);
}

__global__ void k_qsa_batch_tail(const QvDev* dev, const half* raw, QsaCache cache, int n) {
    if (dev->err != QW_OK) return;
    const int slot = blockIdx.x;
    const int i = threadIdx.x;
    const int start = static_cast<int>(dev->position);
    const int last = start + n - 1;
    const int latest = last - (last % qsa_pool + qsa_pool - slot) % qsa_pool;
    if (latest >= start) cache.tail[slot * qsa_index + i] = raw[(latest - start) * qsa_index + i];
}

int project(qw_ctx& ctx, const void* weight, const block_q8_1* input, float* out, int m, int ncols) {
    constexpr size_t row = qsa_width / QK8_0 * sizeof(block_q8_0);
    return qw_mmvq_q8(weight, row, input, out, qsa_width, m, ncols, ctx.compute, ctx.suffix_decode_math);
}

template<bool batch, bool cache_only = false>
int prepare_rows(QvDev* dev, QsaRows rows, QsaCache cache, int nq, half* raw,
                 const float* q_norm, const float* k_norm, const float* iq_norm,
                 const float* ik_norm, cudaStream_t stream) {
    constexpr int blocks = (cache_only ? 0 : qsa_q_heads + qsa_index_heads) + qsa_kv_heads + 1;
    k_qsa_prep<batch, cache_only><<<dim3(blocks, nq), threads, 0, stream>>>(
        dev, rows, cache, nq, raw, q_norm, k_norm, iq_norm, ik_norm);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}
}

QsaCache qw_qsa_cache(const qw_ctx& ctx, int layer) {
    const int which = layer / qsa_pool;
    const size_t rows = size_t(ctx.config.capacity) * qsa_kv_blocks;
    const size_t pool_words = size_t(ctx.config.capacity / qsa_pool) * qsa_index;
    auto* k = static_cast<block_q8_0*>(ctx.kv) + which * 2 * rows;
    auto* pool = static_cast<half*>(ctx.index) + which * pool_words;
    auto* tail = static_cast<half*>(ctx.index) + qsa_layers * pool_words + which * (qsa_pool - 1) * qsa_index;
    return {k, k + rows, pool, tail};
}

int qw_launch_qsa_prep(qw_ctx& ctx, QsaScratch* s, const float* mixed, int layer, int nq, half* raw) {
    if (layer < 0 || layer >= QW_LAYERS || layer % qsa_pool != qsa_pool - 1 ||
        nq < 1 || nq > qsa_window) return QW_EINVAL;
    const auto& w = ctx.dense[layer + 1];
    const int ncols = nq == 1 || ctx.suffix_decode_math ? nq : qsa_window;
    int status = qw_quantize_q8_1(mixed, s->packed, qsa_width, nq, ctx.compute);
    if (status != QW_OK) return status;
    const int blocks = qsa_width / QK8_1;
    if (ncols > nq && cudaMemsetAsync(s->packed + nq * blocks, 0,
        (ncols - nq) * blocks * sizeof(block_q8_1), ctx.compute) != cudaSuccess) return QW_ECUDA;
    status = project(ctx, w[QsaQ], s->packed, s->query_gate[0], 2 * qsa_values, ncols);
    if (status == QW_OK) status = project(ctx, w[QsaK], s->packed, s->key[0], qsa_kv_heads * qsa_head, ncols);
    if (status == QW_OK) status = project(ctx, w[QsaV], s->packed, s->value[0], qsa_kv_heads * qsa_head, ncols);
    if (status != QW_OK) return status;
    // The pinned indexer encodes the activation as BF16 before both dots.
    // Use attention scratch before PV has any live values there.
    float* indexed = s->attention[0];
    status = qw_qsa_project_input(ctx, mixed, indexed, nq);
    if (status != QW_OK) return status;
    status = qw_gemv_bf16(w[IndexQ], indexed, s->index_query[0],
        qsa_width, qsa_index_heads * qsa_index, nq, ctx.compute);
    if (status == QW_OK) status = qw_gemv_bf16(w[IndexK], indexed, s->index_key[0],
        qsa_width, qsa_index, nq, ctx.compute);
    if (status != QW_OK) return status;
    status = qw_prepare_qsa_rows(ctx, qw_qsa_rows(s), layer, nq, raw);
    return status == QW_OK && raw ? qw_qsa_finish_pools(ctx, layer, raw, nq) : status;
}

int qw_qsa_project_input(qw_ctx& ctx, const float* mixed, float* indexed, int nq) {
    k_qsa_index_input<<<nq * qsa_width / threads, threads, 0, ctx.compute>>>(mixed, indexed);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_prepare_qsa_rows(qw_ctx& ctx, QsaRows s, int layer, int nq, half* raw) {
    const auto& w = ctx.dense[layer + 1];
    const auto cache = qw_qsa_cache(ctx, layer);
    const auto launch = [&]<bool batch> {
        return prepare_rows<batch>(ctx.dev, s, cache, nq, raw,
            static_cast<const float*>(w[QsaQNorm]), static_cast<const float*>(w[QsaKNorm]),
            static_cast<const float*>(w[IndexQNorm]), static_cast<const float*>(w[IndexKNorm]), ctx.compute);
    };
    return raw ? launch.template operator()<true>() : launch.template operator()<false>();
}

int qw_qsa_finish_pools(qw_ctx& ctx, int layer, const half* raw, int nq) {
    const auto cache = qw_qsa_cache(ctx, layer);
    const auto stream = ctx.compute;
    k_qsa_pool_batch<<<(nq + qsa_pool - 1) / qsa_pool + 1, threads, 0, stream>>>(
        ctx.dev, raw, cache, nq, static_cast<const float*>(ctx.dense[layer + 1][IndexKNorm]));
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    k_qsa_batch_tail<<<qsa_pool - 1, qsa_index, 0, stream>>>(ctx.dev, raw, cache, nq);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}
