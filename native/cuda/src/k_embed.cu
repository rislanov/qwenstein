#include "c2.cuh"
#include "dequantize.cuh"
#include "mmvq.h"

namespace {
constexpr int ple_heads = 16;
constexpr int ple_width = 128;
constexpr int history_size = 9;

__global__ void k_embed(const qw_token_input* input, float* residual) {
    const int col = blockIdx.z;
    const int stream = blockIdx.y;
    const int block = blockIdx.x;
    dequantize_q5_K(input[col].embd_row, block,
                    residual + col * residual_width + stream * width + block * QK_K, threadIdx.x);
}

__global__ void k_ple_embed(const qw_token_input* input, float* embedding) {
    const int col = blockIdx.y;
    const int head = blockIdx.x;
    if (threadIdx.x % 8 < ple_width / QK4_NL) {
        dequantize_iq4_nl(input[col].ple_rows[head], 0,
                          embedding + col * width + head * ple_width, threadIdx.x);
    }
    __syncwarp();
    // Both v1 PLE projectors round the activation to BF16 before the dot product.
    float* row = embedding + col * width + head * ple_width;
    for (int i = threadIdx.x; i < ple_width; i += 32) row[i] = __bfloat162float(__float2bfloat16_rn(row[i]));
}

__global__ void k_value_gate(const float* key, const float* value, const float* residual,
                             const float* key_norm, const float* query_norm, float* gated) {
    __shared__ float sums[norm_threads / 32];
    const int col = blockIdx.y;
    const int stream = blockIdx.x;
    const int off = col * residual_width + stream * width;
    const int gamma_off = stream * width;
    const float ks = rms_scale(key + off, sums);
    const float qs = rms_scale(residual + off, sums);
    float dot = 0;
    for (int i = threadIdx.x; i < width; i += norm_threads) {
        const float k = (key[off + i] * ks) * key_norm[gamma_off + i];
        const float q = (residual[off + i] * qs) * query_norm[gamma_off + i];
        dot = __fadd_rn(dot, __fmul_rn(k, q));
    }
    constexpr float inv_sqrt_width = 0.0220970869f;
    const float scaled = reduce_block<false>(dot, sums) * inv_sqrt_width;
    const float root = scaled == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(scaled), 1e-6f)), scaled);
    const float gate = sigmoid(root);
    for (int i = threadIdx.x; i < width; i += norm_threads) gated[off + i] = value[col * width + i] * gate;
}

__global__ void k_ple_conv(const qw_token_input* input, const float* gated, const float* norm,
                           const half* weights, float* history, float* residual, int k) {
    __shared__ float sums[norm_threads / 32];
    const int stream = blockIdx.x;
    for (int col = 0; col < k; ++col) {
        const int oldest = input[col].position % history_size;
        const int tap9 = oldest * residual_width;
        const int tap6 = (oldest + 3) % history_size * residual_width;
        const int tap3 = (oldest + 6) % history_size * residual_width;
        const int off = col * residual_width + stream * width;
        const float scale = rms_scale(gated + off, sums);
        for (int i = threadIdx.x; i < width; i += norm_threads) {
            const int lane = stream * width + i;
            const float g = gated[off + i];
            const float normal = (g * scale) * norm[lane];
            const half* taps = weights + lane * 4;
            const float c = __fmul_rn(__half2float(taps[0]), history[tap9 + lane])
                + __fmul_rn(__half2float(taps[1]), history[tap6 + lane])
                + __fmul_rn(__half2float(taps[2]), history[tap3 + lane])
                + __fmul_rn(__half2float(taps[3]), normal);
            residual[off + i] += g + __fmul_rn(c, sigmoid(c));
            history[tap9 + lane] = normal;
        }
    }
}
}

int qw_launch_embed(qw_ctx& ctx, C2Scratch* s, const qw_token_input* rows, int k) {
    return qw_embed_rows(ctx, rows, s->residual[0], k);
}

int qw_embed_rows(qw_ctx& ctx, const qw_token_input* rows, float* residual, int k) {
    k_embed<<<dim3(width / QK_K, streams, k), 64, 0, ctx.compute>>>(rows, residual);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_launch_ple(qw_ctx& ctx, C2Scratch* s, int k) {
    return qw_ple_rows(ctx, s->tokens, s->residual[0], s->ple.embedding[0], s->ple.key[0],
                        s->ple.value[0], s->ple.gated[0], k);
}

int qw_ple_rows(qw_ctx& ctx, const qw_token_input* rows, float* residual, float* embedding,
                 float* key, float* value, float* gated, int k) {
    k_ple_embed<<<dim3(ple_heads, k), 32, 0, ctx.compute>>>(rows, embedding);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    constexpr int layer = 1;
    int status = qw_gemv_bf16(tensor<void>(ctx, layer, PleKey), embedding, key, width,
                              residual_width, k, ctx.compute);
    if (status != QW_OK) return status;
    status = qw_gemv_bf16(tensor<void>(ctx, layer, PleValue), embedding, value, width,
                           width, k, ctx.compute);
    if (status != QW_OK) return status;
    k_value_gate<<<dim3(streams, k), norm_threads, 0, ctx.compute>>>(
        key, value, residual, tensor<float>(ctx, layer, PleKeyNorm),
        tensor<float>(ctx, layer, PleQueryNorm), gated);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    k_ple_conv<<<streams, norm_threads, 0, ctx.compute>>>(rows, gated,
        tensor<float>(ctx, layer, PleConvNorm), tensor<half>(ctx, layer, PleConv),
        static_cast<float*>(ctx.ple), residual, k);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}
