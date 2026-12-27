#include "mmvq.h"

#include "ggml-mmvq.inc"
#include "convert.cuh"
#include "ggml-quantize.inc"

#include <limits>

namespace {
constexpr int ada_warp = 32;
constexpr auto ada_mmvq_table = MMVQ_PARAMETERS_GENERIC;
// The pinned init_fastdiv_values(1) tuple for a single channel or sample.
constexpr uint3 divide_by_one{1, 0, 1};

int launch_status() {
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

template<ggml_type type, int ncols, bool small_k = false>
int dense_mmvq(const void* weights, uint32_t row, const void* xq, float* y,
               uint32_t k, uint32_t m, cudaStream_t stream, int channels = 1) {
    constexpr int warps = calc_nwarps(type, ncols, ada_mmvq_table, small_k);
    constexpr int rows = calc_rows_per_block(type, ncols, ada_mmvq_table, small_k, warps);
    if (m % rows != 0) return QW_EINVAL;
    const auto [grid, block] = calc_launch_params<type>(ncols, m, channels, 1, ada_warp, ada_mmvq_table, small_k);
    mul_mat_vec_q<type, ncols, false, small_k><<<grid, block, 0, stream>>>(
        weights, xq, nullptr, {}, y, k, {}, row, k / QK8_1, m,
        divide_by_one, 0, k / QK8_1, m, divide_by_one, 0, 0, 0, 0);
    return launch_status();
}

template<ggml_type type, typename weight_block>
int mmvq(const void* weights, int64_t stride, const void* xq, const int32_t* ids,
         float* y, int k, int m, int ncols, cudaStream_t stream, bool scalar_columns = false) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const auto row = stride / int64_t(sizeof(weight_block));
    if (k % qk != 0 || stride % sizeof(weight_block) != 0 || row < k / qk ||
        row > std::numeric_limits<uint32_t>::max() / m) return QW_EINVAL;

    if (ids) {
        constexpr int rows = 2;
        if (m % rows != 0) return QW_EINVAL;
        const dim3 block(ada_warp, ncols);
        mul_mat_vec_q_moe<type, rows><<<m / rows, block, 0, stream>>>(
            weights, xq, ids, {}, y, k, divide_by_one, m, row, k / QK8_1,
            m, row * m, 0, 0, ncols, 1);
        return launch_status();
    }
    if (ncols > 1 && !scalar_columns) return dense_mmvq<type, 8>(weights, row, xq, y, k, m, stream);

    // Match the pinned Ada single-column geometry for short K.
    constexpr int warps = calc_nwarps(type, 1, ada_mmvq_table);
    constexpr int blocks_per_warp = get_vdr_mmvq(type) * ada_warp / ggml_cuda_type_traits<type>::qi;
    if constexpr (warps > 1) {
        if (k / qk < warps * blocks_per_warp) {
            return dense_mmvq<type, 1, true>(weights, row, xq, y, k, m, stream, ncols);
        }
    }
    return dense_mmvq<type, 1>(weights, row, xq, y, k, m, stream, ncols);
}

int dispatch_mmvq(int type, const void* weights, int64_t stride, const void* xq,
                  const int32_t* ids, float* y, int k, int m, int ncols, cudaStream_t stream) {
    if (!weights || !xq || !y || k <= 0 || m <= 0 || stride <= 0 || ncols < 1 || ncols > 8) {
        return QW_EINVAL;
    }
    switch (type) {
        case GGML_TYPE_Q8_0: return mmvq<GGML_TYPE_Q8_0, block_q8_0>(weights, stride, xq, ids, y, k, m, ncols, stream);
        case GGML_TYPE_Q4_K: return mmvq<GGML_TYPE_Q4_K, block_q4_K>(weights, stride, xq, ids, y, k, m, ncols, stream);
        case GGML_TYPE_Q5_K: return mmvq<GGML_TYPE_Q5_K, block_q5_K>(weights, stride, xq, ids, y, k, m, ncols, stream);
        case GGML_TYPE_Q6_K: return mmvq<GGML_TYPE_Q6_K, block_q6_K>(weights, stride, xq, ids, y, k, m, ncols, stream);
        case GGML_TYPE_IQ4_XS: return mmvq<GGML_TYPE_IQ4_XS, block_iq4_xs>(weights, stride, xq, ids, y, k, m, ncols, stream);
        case GGML_TYPE_IQ4_NL: return mmvq<GGML_TYPE_IQ4_NL, block_iq4_nl>(weights, stride, xq, ids, y, k, m, ncols, stream);
        default: return QW_EINVAL;
    }
}

template<typename Weight, int columns>
__global__ void gemv(const Weight* weights, const float* x, float* y, int k, int m) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * columns;
    if (row >= m) return;

    weights += size_t(row) * k;
    x += size_t(col) * k;
    constexpr int lanes_per_load = 16 / sizeof(Weight);
    float sum[columns] = {};
    for (int i = threadIdx.x * lanes_per_load; i < k; i += ada_warp * lanes_per_load) {
        if constexpr (sizeof(Weight) == sizeof(float)) {
            const auto w = *reinterpret_cast<const float4*>(weights + i);
            #pragma unroll
            for (int c = 0; c < columns; ++c) {
                const auto a = *reinterpret_cast<const float4*>(x + size_t(c) * k + i);
                sum[c] = fmaf(w.x, a.x, sum[c]);
                sum[c] = fmaf(w.y, a.y, sum[c]);
                sum[c] = fmaf(w.z, a.z, sum[c]);
                sum[c] = fmaf(w.w, a.w, sum[c]);
            }
        } else {
            const auto w = *reinterpret_cast<const uint4*>(weights + i);
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float low = __bfloat162float(__ushort_as_bfloat16(words[j]));
                const float high = __bfloat162float(__ushort_as_bfloat16(words[j] >> 16));
                #pragma unroll
                for (int c = 0; c < columns; ++c) {
                    const auto* a = x + size_t(c) * k + i + 2 * j;
                    sum[c] = fmaf(low, a[0], sum[c]);
                    sum[c] = fmaf(high, a[1], sum[c]);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < columns; ++c) {
        const float result = warp_reduce_sum<ada_warp>(sum[c]);
        if (threadIdx.x == 0) y[size_t(col + c) * m + row] = result;
    }
}

template<typename Weight>
int launch_gemv(const Weight* weights, const float* x, float* y, int k, int m,
                int ncols, cudaStream_t stream) {
    if (!weights || !x || !y || k <= 0 || m <= 0 || ncols < 1 || ncols > 4096 ||
        k % (16 / sizeof(Weight)) != 0 || reinterpret_cast<uintptr_t>(weights) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0) return QW_EINVAL;
    constexpr int warps_per_block = 4;
    const int row_blocks = (m - 1) / warps_per_block + 1;
    const dim3 block(ada_warp, warps_per_block);
    if (ncols >= 64 && ncols % 4 == 0) {
        gemv<Weight, 4><<<dim3(row_blocks, ncols / 4), block, 0, stream>>>(weights, x, y, k, m);
    } else if (ncols >= 64 && ncols % 2 == 0) {
        gemv<Weight, 2><<<dim3(row_blocks, ncols / 2), block, 0, stream>>>(weights, x, y, k, m);
    } else {
        gemv<Weight, 1><<<dim3(row_blocks, ncols), block, 0, stream>>>(weights, x, y, k, m);
    }
    return launch_status();
}

constexpr int hc_width = 2048;
constexpr int hc_streams = 4;
constexpr int hc_low_blocks = 256 / QK8_0;
constexpr int hc_warps = 8;

template<bool window>
__global__ void hc_up_mix(const void* weights, const block_q8_1* xq, const float* normalized,
                          float* mixed) {
    if constexpr (window) {
        const int col = blockIdx.y;
        xq += col * hc_low_blocks;
        normalized += col * hc_width * hc_streams;
        mixed += col * hc_width;
    }
    const int lane = threadIdx.x;
    constexpr int group = ada_warp / hc_streams;
    const int stream = lane / group;
    const int first_lane = lane % group;
    const int i = blockIdx.x * hc_warps + threadIdx.y;
    const int row = stream * hc_width + i;
    constexpr int lanes_per_block = QI8_0 / VDR_Q8_0_Q8_1_MMVQ;
    const int kqs = (first_lane % lanes_per_block) * VDR_Q8_0_Q8_1_MMVQ;
    float gate = 0.0f;
    for (int kbx = first_lane / lanes_per_block; kbx < hc_low_blocks; kbx += group / lanes_per_block) {
        gate += vec_dot_q8_0_q8_1(weights, xq + kbx, row * hc_low_blocks + kbx, kqs);
    }
    gate = warp_reduce_sum<group, true>(gate);
    const float term = first_lane == 0 ? normalized[row] * (1.0f / (1.0f + expf(-gate))) : 0.0f;
    constexpr uint32_t full = 0xFFFFFFFFu;
    float sum = __shfl_sync(full, term, 0) + __shfl_sync(full, term, group);
    sum += __shfl_sync(full, term, 2 * group);
    sum += __shfl_sync(full, term, 3 * group);
    if (lane == 0) mixed[i] = 0.25f * sum;
}
}

int qw_mmvq_hc_up_mix(const void* weights, const void* xq, const float* normalized,
                        float* mixed, cudaStream_t stream) {
    hc_up_mix<false><<<hc_width / hc_warps, dim3(ada_warp, hc_warps), 0, stream>>>(
        weights, static_cast<const block_q8_1*>(xq), normalized, mixed);
    return launch_status();
}

int qw_mmvq_hc_up_mix_window(const void* weights, const void* xq, const float* normalized,
                              float* mixed, int k, cudaStream_t stream) {
    hc_up_mix<true><<<dim3(hc_width / hc_warps, k), dim3(ada_warp, hc_warps), 0, stream>>>(
        weights, static_cast<const block_q8_1*>(xq), normalized, mixed);
    return launch_status();
}

int qw_quantize_q8_1(const float* x, void* xq, int k, int ncols, cudaStream_t stream) {
    if (!x || !xq || k <= 0 || k % QK8_1 != 0 || ncols < 1 || ncols > 8) return QW_EINVAL;
    constexpr int threads = CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 grid((k - 1) / threads + 1, ncols);
    quantize_q8_1<<<grid, threads, 0, stream>>>(x, xq, k, k, 0, 0, k, ncols, divide_by_one);
    return launch_status();
}

int qw_mmvq(int type, const void* weights, int64_t stride, const void* xq, float* y,
             int k, int m, int ncols, cudaStream_t stream) {
    return dispatch_mmvq(type, weights, stride, xq, nullptr, y, k, m, ncols, stream);
}

int qw_mmvq_q8(const void* weights, int64_t stride, const void* xq, float* y,
                int k, int m, int ncols, cudaStream_t stream, bool scalar_columns) {
    if (!scalar_columns || ncols == 1) {
        return qw_mmvq(GGML_TYPE_Q8_0, weights, stride, xq, y, k, m, ncols, stream);
    }
    if (!weights || !xq || !y || k <= 0 || m <= 0 || stride <= 0 || ncols < 2 || ncols > 512) {
        return QW_EINVAL;
    }
    // Each channel shares the weights and uses the scalar decode reduction for one input row.
    return mmvq<GGML_TYPE_Q8_0, block_q8_0>(weights, stride, xq, nullptr, y, k, m,
                                         ncols, stream, true);
}

int qw_mmvq_ids(int type, const void* slots, int64_t stride, const void* xq, const int32_t* ids,
                 float* y, int k, int m, int ncols, cudaStream_t stream) {
    if (!ids) return QW_EINVAL;
    return dispatch_mmvq(type, slots, stride, xq, ids, y, k, m, ncols, stream);
}

int qw_gemv_bf16(const void* weights, const float* x, float* y,
                  int k, int m, int ncols, cudaStream_t stream) {
    return launch_gemv(static_cast<const nv_bfloat16*>(weights), x, y, k, m, ncols, stream);
}

int qw_gemv_f32(const float* weights, const float* x, float* y,
                 int k, int m, int ncols, cudaStream_t stream) {
    return launch_gemv(weights, x, y, k, m, ncols, stream);
}
