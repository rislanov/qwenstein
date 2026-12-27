#include "qsa.cuh"
#include "mmvq.h"
#include "qsa_topk.cuh"
#include <math_constants.h>

namespace {
constexpr int vector_threads = 256;
constexpr int qk_rows = 32;
constexpr float index_scale = 0.0883883461f;
constexpr float qk_scale = 0.0625f;

template<template <class> class Reduce, class T>
__device__ T block_reduce(T value, T* scratch) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset /= 2) {
        value = Reduce<T>{}(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    T block = scratch[lane];
    for (int offset = 16; offset > 0; offset /= 2) {
        block = Reduce<T>{}(block, __shfl_xor_sync(0xffffffffu, block, offset));
    }
    return block;
}

template<class T> struct Add { __device__ T operator()(T a, T b) const { return a + b; } };
template<class T> struct Max { __device__ T operator()(T a, T b) const { return fmaxf(a, b); } };

__device__ __forceinline__ float q8_value(const block_q8_0& block, const int lane) {
    return __half2float(block.d) * static_cast<float>(block.qs[lane]);
}

__device__ float qsa_dot4(float4 a, float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

__global__ void k_qsa_score(QvDev* dev, const QsaScratch* s, QsaCache cache, float* scores, int groups) {
    const int col = blockIdx.y;
    const int visible = (dev->position + col + 1) / qsa_pool;
    if (visible <= qsa_top) return;
    __shared__ float4 query[qsa_index_heads * qsa_index / 4];
    const int tid = threadIdx.x;
    if (tid < qsa_index_heads * qsa_index / 4) {
        query[tid] = reinterpret_cast<const float4*>(s->index_query[col])[tid];
    }
    __syncthreads();
    const int group = blockIdx.x * (vector_threads / 32) + tid / 32;
    if (group >= visible) return;
    const int lane = tid % 32;
    const half2* src = reinterpret_cast<const half2*>(cache.pool + group * qsa_index + 4 * lane);
    const float2 a = __half22float2(src[0]);
    const float2 b = __half22float2(src[1]);
    const float4 key = {a.x, a.y, b.x, b.y};
    float value = 0.0f;
    for (int h = 0; h < qsa_index_heads; ++h) {
        const float dot = warp_reduce_sum<32>(qsa_dot4(query[h * 32 + lane], key));
        value += fmaxf(0.0f, dot) * index_scale;
        if (lane == 0 && !isfinite(dot)) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
    }
    if (lane == 0) {
        if (!isfinite(value)) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
        scores[col * groups + group] = value;
    }
}

__global__ void k_qsa_select(QvDev* dev, QsaColumn* work, const float* scores, int groups, int layer, int state_col) {
    __shared__ QsaTopK scratch;
    __shared__ bool enabled;
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    const int position = dev->position + col;
    const int visible = (position + 1) / qsa_pool;
    auto& result = work[col];
    if (tid == 0) {
        enabled = dev->err == QW_OK;
        const bool contiguous = visible <= qsa_top;
        const int n = contiguous ? position + 1 : qsa_top * qsa_pool + (position + 1) % qsa_pool;
        result.contiguous = contiguous;
        result.count = enabled ? n : 0;
        if (col == state_col) {
            dev->n_rows[layer] = result.count;
            dev->contiguous[layer] = contiguous;
        }
    }
    __syncthreads();
    if (!enabled || visible <= qsa_top) return;
    qsa_topk(scores + col * groups, visible, scratch, dev);
    if (scratch.count != qsa_top) return;
    if (tid < qsa_top) {
        const int first = scratch.output[tid] * qsa_pool;
        for (int i = 0; i < qsa_pool; ++i) result.rows[tid * qsa_pool + i] = first + i;
    }
    if (tid < (position + 1) % qsa_pool) result.rows[qsa_top * qsa_pool + tid] = visible * qsa_pool + tid;
}

__global__ void k_qsa_qk(QvDev* dev, QsaRows s, QsaColumn* work, QsaCache cache) {
    const int col = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    auto& data = work[col];
    const int n = data.count;
    const int first = blockIdx.x * qk_rows;
    if (first >= n) return;
    __shared__ float query[qsa_q_heads][qsa_head];
    for (int i = tid; i < qsa_values; i += vector_threads) {
        query[i / qsa_head][i % qsa_head] = s.query_gate[col * 2 * qsa_values + i + i / qsa_head * qsa_head];
    }
    __syncthreads();
    for (int i = first + warp; i < first + qk_rows && i < n; i += vector_threads / 32) {
        const int row = data.contiguous ? i : data.rows[i];
        float key[qsa_kv_heads][8];
        const int grouped = lane / 4;
        const int low = (lane % 4) * 8;
        for (int g = 0; g < qsa_kv_heads; ++g) {
            const auto& block = cache.k[row * qsa_kv_blocks + g * qsa_row_blocks + grouped];
            for (int j = 0; j < 8; ++j) key[g][j] = q8_value(block, low + j);
        }
        for (int head = 0; head < qsa_q_heads; ++head) {
            float dot = 0.0f;
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(query[head][8 * lane + j], key[head / 8][j], dot);
            }
            dot = warp_reduce_sum<32, true>(dot) * qk_scale;
            if (lane == 0) {
                if (!isfinite(dot)) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
                data.probabilities[head][i] = dot;
            }
        }
    }
}

__global__ void k_qsa_softmax(QsaColumn* work) {
    const int col = blockIdx.y;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    auto& data = work[col];
    const int n = data.count;
    if (n == 0) return;
    __shared__ float maxima[32], masses[32];
    float* scores = data.probabilities[head];
    float top = -CUDART_INF_F;
    for (int i = tid; i < n; i += qsa_select_threads) top = fmaxf(top, scores[i]);
    const float maximum = block_reduce<Max>(top, maxima);
    float sum = 0.0f;
    for (int i = tid; i < n; i += qsa_select_threads) {
        const float exp = expf(scores[i] - maximum);
        scores[i] = exp;
        sum += exp;
    }
    const float mass = block_reduce<Add>(sum, masses);
    if (tid == 0) data.inverse_mass[head] = 1.0f / mass;
}

__global__ void k_qsa_pv(QsaColumn* work, QsaCache cache) {
    const int chunk = blockIdx.x;
    const int group = blockIdx.y;
    const int col = blockIdx.z;
    const int lane = threadIdx.x;
    auto& data = work[col];
    const int first = chunk * qsa_chunk;
    const int count = min(qsa_chunk, data.count - first);
    if (count <= 0) return;
    __shared__ float ps[8][qsa_chunk];
    __shared__ int rows[qsa_chunk];
    const int head_base = 8 * group;
    for (int i = lane; i < 8 * qsa_chunk; i += vector_threads) {
        const int row = i % qsa_chunk;
        if (row < count) ps[i / qsa_chunk][row] = data.probabilities[head_base + i / qsa_chunk][first + row];
    }
    if (lane < count) rows[lane] = data.contiguous ? first + lane : data.rows[first + lane];
    __syncthreads();
    float sums[8] = {};
    for (int i = 0; i < count; ++i) {
        const auto& v = cache.v[rows[i] * qsa_kv_blocks + group * qsa_row_blocks + lane / QK8_0];
        const float value = q8_value(v, lane % QK8_0);
        for (int h = 0; h < 8; ++h) sums[h] = fmaf(ps[h][i], value, sums[h]);
    }
    for (int h = 0; h < 8; ++h) data.partial[chunk][head_base + h][lane] = sums[h];
}

__global__ void k_qsa_combine(QsaRows s, const QsaColumn* work) {
    const int col = blockIdx.y;
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const auto& data = work[col];
    const int chunks = (data.count + qsa_chunk - 1) / qsa_chunk;
    float value = 0.0f;
    for (int i = 0; i < chunks; ++i) value += data.partial[i][head][lane];
    const float gate = s.query_gate[col * 2 * qsa_values + (2 * head + 1) * qsa_head + lane];
    s.attention[col * qsa_values + head * qsa_head + lane] = chunks > 0
        ? (value * data.inverse_mass[head]) * (1.0f / (1.0f + expf(-gate))) : 0.0f;
}
}

void qw_qsa_scores(QvDev* dev, const QsaScratch* s, QsaCache cache, float* scores,
                    int groups, int nq, cudaStream_t stream) {
    constexpr int score_rows = vector_threads / 32;
    k_qsa_score<<<dim3(max(1, (groups + score_rows - 1) / score_rows), nq), vector_threads, 0, stream>>>(
        dev, s, cache, scores, groups);
}

void qw_qsa_select(QvDev* dev, QsaColumn* work, const float* scores, int groups,
                    int layer, int nq, cudaStream_t stream, bool last) {
    k_qsa_select<<<nq, qsa_select_threads, 0, stream>>>(dev, work, scores, groups, layer, last ? nq - 1 : 0);
}

void qw_qsa_attention(QvDev* dev, QsaScratch* s, QsaColumn* work, QsaCache cache,
                       int nq, cudaStream_t stream) {
    qw_qsa_attention_rows(dev, qw_qsa_rows(s), work, cache, nq, stream);
}

void qw_qsa_attention_rows(QvDev* dev, QsaRows s, QsaColumn* work, QsaCache cache,
                            int nq, cudaStream_t stream) {
    k_qsa_qk<<<dim3((qsa_rows + qk_rows - 1) / qk_rows, nq), vector_threads, 0, stream>>>(dev, s, work, cache);
    k_qsa_softmax<<<dim3(qsa_q_heads, nq), qsa_select_threads, 0, stream>>>(work);
    k_qsa_pv<<<dim3(qsa_parts, qsa_kv_heads, nq), vector_threads, 0, stream>>>(work, cache);
    k_qsa_combine<<<dim3(qsa_q_heads, nq), qsa_head, 0, stream>>>(s, work);
}

int qw_launch_qsa(qw_ctx& ctx, QsaScratch* s, const float* mixed, int layer, int nq, half* raw) {
    int status = qw_launch_qsa_prep(ctx, s, mixed, layer, nq, raw);
    if (status != QW_OK) return status;
    const auto stream = ctx.compute;
    const auto cache = qw_qsa_cache(ctx, layer);
    const int groups = ctx.config.capacity / qsa_pool;
    auto* work = reinterpret_cast<QsaColumn*>(s + 1);
    auto* scores = reinterpret_cast<float*>(work + nq);
    qw_qsa_scores(ctx.dev, s, cache, scores, groups, nq, stream);
    qw_qsa_select(ctx.dev, work, scores, groups, layer / qsa_pool, nq, stream, nq > 1);
    qw_qsa_attention(ctx.dev, s, work, cache, nq, stream);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;

    const int ncols = nq == 1 || ctx.suffix_decode_math ? nq : qsa_window;
    constexpr int blocks = qsa_values / QK8_1;
    status = qw_quantize_q8_1(s->attention[0], s->packed, qsa_values, nq, stream);
    if (status != QW_OK) return status;
    if (ncols > nq && cudaMemsetAsync(s->packed + nq * blocks, 0,
        (ncols - nq) * blocks * sizeof(block_q8_1), stream) != cudaSuccess) return QW_ECUDA;
    return qw_mmvq_q8(ctx.dense[layer + 1][QsaOut], qsa_values / QK8_0 * sizeof(block_q8_0),
        s->packed, s->output[0], qsa_values, qsa_width, ncols, stream, ctx.suffix_decode_math);
}
