#pragma once

#include "engine.cuh"
#include "common.cuh"

constexpr int width = 2048;
constexpr int streams = 4;
constexpr int residual_width = width * streams;
constexpr int window = 8;
constexpr int hc_rank = 256;
constexpr int norm_threads = 256;

struct alignas(16) C2Scratch {
    qw_token_input tokens[window];
    alignas(16) float residual[window][residual_width];
    float mixed[window][width];
    float write_gate[window][streams];
    union {
        struct {
            float normalized[window][residual_width];
            float gates[window][residual_width];
            float low[window][hc_rank + streams];
            block_q8_1 input_q[window][residual_width / QK8_1];
            block_q8_1 low_q[window][hc_rank / QK8_1];
        } hc;
        struct {
            float embedding[window][width];
            float key[window][residual_width];
            float value[window][width];
            float gated[window][residual_width];
        } ple;
    };
};

// Dense slot zero is global. Layers 0..39 follow it.
template<typename T>
const T* tensor(const qw_ctx& ctx, int layer, DenseRole role) {
    return static_cast<const T*>(ctx.dense[layer + 1][role]);
}

template<bool reuse = true, int threads = norm_threads>
__device__ inline float reduce_block(float partial, float* shared) {
    const int tid = threadIdx.x;
    partial = warp_reduce_sum<32>(partial);
    if ((tid % 32) == 0) shared[tid / 32] = partial;
    __syncthreads();
    if (tid < 32) {
        const float total = warp_reduce_sum<32>(tid < threads / 32 ? shared[tid] : 0.0f);
        if (tid == 0) shared[0] = total;
    }
    __syncthreads();
    const float total = shared[0];
    if constexpr (reuse) __syncthreads();
    return total;
}

template<bool reuse = true>
__device__ inline float rms_scale(const float* values, float* shared) {
    float partial = 0;
    for (int i = threadIdx.x; i < width; i += norm_threads) {
        const float v = values[i];
        partial = __fadd_rn(partial, __fmul_rn(v, v));
    }
    const float mean = reduce_block<reuse>(partial, shared) / width;
    return 1.0f / sqrtf(mean + 1e-6f);
}

__device__ inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// qw_open owns all arrays. These launchers enqueue work on its compute stream.
int qw_launch_embed(qw_ctx&, C2Scratch*, const qw_token_input* device_accessible, int k);
int qw_launch_ple(qw_ctx&, C2Scratch*, int k);
int qw_launch_hc(qw_ctx&, C2Scratch*, int site, int k);
int qw_launch_hc_post(qw_ctx&, float* residual, const float* projected, const float* write_gate, int k);

enum class LayerProbe { AttentionInput, ExpertInput, Residual };

inline int qw_probe_layer(const qw_ctx& ctx, int layer, LayerProbe part, const float* row) {
    if (!ctx.layer_probe) return QW_OK;
    const int offset = static_cast<int>(part) * width;
    const int count = part == LayerProbe::Residual ? residual_width : width;
    auto* output = ctx.layer_probe + layer * (2 * width + residual_width) + offset;
    return cudaMemcpyAsync(output, row, count * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute) == cudaSuccess
        ? QW_OK : QW_ECUDA;
}
int qw_embed_rows(qw_ctx&, const qw_token_input*, float* residual, int n);
int qw_ple_rows(qw_ctx&, const qw_token_input*, float* residual, float* embedding,
                 float* key, float* value, float* gated, int n);
int qw_hc_mmq(qw_ctx&, int site, const float* residual, float* normalized, float* low,
                float* gates, float* mixed, float* write_gate, void* packed, int n);
