#include "profile_ranges.hpp"
#include "mmq.h"
#include "quantize.cuh"
#include "convert.cuh"
#include "ggml-mmq-quantize.inc"
#include "diagnostic.cuh"
#include "moe_quant.cuh"
#include "q8_encode.cuh"

namespace {
constexpr int ada = GGML_CUDA_CC_ADA_LOVELACE;
constexpr int small_tile = 16;
constexpr int dense_tile = 64;
constexpr int expert_tile = 32;
constexpr uint3 divide_by_one{1, 0, 1};
constexpr ggml_glu_op unused_glu = GGML_GLU_OP_REGLU;

bool valid_k(int k) { return k > 0 && k % MMQ_ITER_K == 0; }

int status() { return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA; }

int padded_k(int k) { return GGML_PAD(k, MATRIX_ROW_PADDING); }

template<bool gdn>
__global__ void pack_decode_q8(const float* x, block_q8_1_mmq* packed, int k, int n, QvDev* dev) {
    const int lane = threadIdx.x % QK8_1;
    const int group = threadIdx.x / QK8_1;
    const int column = blockIdx.y;
    const int feature = blockIdx.x * QK8_1_MMQ + threadIdx.x;
    const float value = feature < k ? x[column * k + feature] : 0.0f;
    auto& out = packed[blockIdx.x * n + column];
    if constexpr (gdn) {
        const auto q = qw_encode_q8_0(value);
        out.qs[threadIdx.x] = q.code;
        if (lane == 0) {
            out.d4[group] = __half2float(q.scale);
            if (!q.valid) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
        }
    } else {
        const float amax = warp_reduce_max<QK8_1>(fabsf(value));
        const float scale = amax / 127.0f;
        out.qs[threadIdx.x] = amax == 0.0f ? 0 : roundf(value / scale);
        if (lane == 0) out.d4[group] = __half2float(__float2half_rn(scale));
    }
}

template<bool sum, bool correction = false, bool split = false>
__global__ void pack_routed_q8k(const float* x, const int32_t* rows, block_q8_1_mmq* packed,
                                int k, int n, QvDev* dev, block_q8_1_mmq* low = nullptr) {
    static_assert(QK_K == 2 * QK8_1_MMQ);
    const int tid = threadIdx.x;
    const int column = blockIdx.y + blockIdx.z * gridDim.y;
    if (column >= n) return;
    const int source = rows ? rows[column] : column;
    const int feature = blockIdx.x * QK_K + tid;
    const float value = feature < k ? x[source * k + feature] : 0.0f;
    const Q8KCode q = quantize_expert_block(value, dev);
    const int offset = tid % QK8_1_MMQ;
    const int block = (blockIdx.x * 2 + tid / QK8_1_MMQ) * n + column;
    auto& out = packed[block];
    out.qs[offset] = q.value;
    if constexpr (split) low[block].qs[offset] = q.value;
    const int group = offset / QK8_1;
    const int lane = offset % QK8_1;
    if constexpr (sum) {
        const int codes = __reduce_add_sync(0xFFFFFFFFu, static_cast<int>(q.value));
        if (lane == 0) {
            const float sum_scale = q.scale * codes;
            const auto high = make_half2(q.scale, sum_scale);
            if constexpr (correction) {
                const auto rounded = __half22float2(high);
                out.ds4[group] = make_half2(q.scale - rounded.x, sum_scale - rounded.y);
            } else {
                out.ds4[group] = high;
                if constexpr (split) {
                    const auto rounded = __half22float2(high);
                    low[block].ds4[group] = make_half2(q.scale - rounded.x, sum_scale - rounded.y);
                }
            }
        }
    } else {
        if (lane == 0) out.d4[group] = q.scale;
    }
}

size_t shared_bytes(const ggml_cuda_mmq_config& config) {
    return config.J * sizeof(int) + ggml_cuda_mmq_get_nbytes_shared_x(config, ada)
        + GGML_PAD(config.J * sizeof(block_q8_1_mmq), config.nthreads * sizeof(int));
}

template<ggml_type type, int width, bool fallback>
int dense(const void* weights, const void* packed, float* output, int m, int n, int k, cudaStream_t stream) {
    constexpr auto config = ggml_cuda_mmq_get_config_ampere(type, width, fallback);
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int k_blocks = k / qk;
    const size_t shared = shared_bytes(config);
    if (cudaFuncSetAttribute((mul_mat_q<type, width, fallback, GGML_PREC_Q8, false, true>),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared))
        != cudaSuccess) return QW_ECUDA;
    mul_mat_q<type, width, fallback, GGML_PREC_Q8, false, true>
        <<<dim3((n + width - 1) / width, (m + config.I - 1) / config.I), dim3(32, config.nthreads / 32), shared, stream>>>(
        static_cast<const char*>(weights), nullptr, static_cast<const int*>(packed), nullptr,
        nullptr, output, nullptr, nullptr, unused_glu, 0.0f, nullptr, nullptr,
        make_uint3(1, 0, k_blocks), m, n, k_blocks, n, m,
        divide_by_one, divide_by_one, 0, 0, 0, divide_by_one, divide_by_one, 0, 0, 0, divide_by_one);
    return status();
}

__global__ void make_tiles(const int32_t* slots, const int32_t* offsets,
                           ggml_cuda_mm_id_tile_spec* tiles, int n) {
    const int expert = blockIdx.x;
    const int begin = offsets[expert];
    const int end = offsets[expert + 1];
    const int slot = slots[expert];
    if (slot < 0 || begin < 0 || end > n || begin >= end) return;
    const int first = begin / expert_tile + expert;
    for (int x = threadIdx.x * expert_tile; begin + x < end; x += blockDim.x * expert_tile) {
        tiles[first + x / expert_tile] = {slot, begin + x, min(end, begin + x + expert_tile), 0};
    }
}

template<ggml_type type>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, expert_tile, false, GGML_PREC_Q8),
                  ggml_cuda_mmq_get_occupancy(type, expert_tile, false, GGML_PREC_Q8))
__global__ void indexed(const char* pool, size_t slot_bytes, const int* packed,
                        const ggml_cuda_mm_id_tile_spec* tiles, float* output, int m, int n, int k_blocks) {
    constexpr int row_tile = ggml_cuda_mmq_get_I(type, expert_tile, false, GGML_PREC_Q8);
    const auto tile = tiles[blockIdx.x];
    if (tile.col_low == tile.col_high) return;
    const int row = blockIdx.y * row_tile;
    const char* weights = pool + static_cast<size_t>(tile.expert) * slot_bytes;
    const int* y = packed + tile.col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    extern __shared__ int destination_ids[];
    if (threadIdx.y == 0) destination_ids[threadIdx.x] = threadIdx.x;
    __syncthreads();
    mul_mat_q_process_tile<type, expert_tile, false, false, GGML_PREC_Q8, false>(
        weights, nullptr, row * k_blocks, y, destination_ids, output + size_t(tile.col_low) * m + row,
        nullptr, nullptr, unused_glu, 0.0f, nullptr, nullptr, k_blocks, n, m,
        m - row - 1, tile.col_high - tile.col_low, 0, k_blocks);
}

template<ggml_type type>
int launch_indexed(const void* pool, size_t slot_bytes, const void* packed,
                   const ggml_cuda_mm_id_tile_spec* tiles, float* output,
                   int m, int n, int k, int tile_count, cudaStream_t stream) {
    constexpr auto config = ggml_cuda_mmq_get_config_ampere(type, expert_tile, false);
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const size_t shared = shared_bytes(config);
    if (m % config.I || cudaFuncSetAttribute(indexed<type>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared)) != cudaSuccess) return QW_EINVAL;
    indexed<type><<<dim3(tile_count, m / config.I), dim3(32, config.nthreads / 32), shared, stream>>>(
        static_cast<const char*>(pool), slot_bytes, static_cast<const int*>(packed), tiles, output, m, n, k / qk);
    return status();
}

template<class Launch>
int dispatch(int type, Launch launch) {
    switch (type) {
        case GGML_TYPE_Q8_0: return launch.template operator()<GGML_TYPE_Q8_0>();
        case GGML_TYPE_IQ4_XS: return launch.template operator()<GGML_TYPE_IQ4_XS>();
        case GGML_TYPE_Q4_K: return launch.template operator()<GGML_TYPE_Q4_K>();
        case GGML_TYPE_Q5_K: return launch.template operator()<GGML_TYPE_Q5_K>();
        case GGML_TYPE_Q6_K: return launch.template operator()<GGML_TYPE_Q6_K>();
        default: return QW_EINVAL;
    }
}

int multiply_ids(int type, const void* pool, size_t slot_bytes, const int32_t* slots, const int32_t* offsets,
                  const void* packed, void* tiles, float* output, int m, int n, int k, int experts,
                  cudaStream_t stream) {
    const int tile_count = n / expert_tile + experts;
    qw19::Range setup("tiles", type, n);
    if (cudaMemsetAsync(tiles, 0, qw_mmq_tile_bytes(n, experts), stream) != cudaSuccess) return QW_ECUDA;
    auto* descriptions = static_cast<ggml_cuda_mm_id_tile_spec*>(tiles);
    make_tiles<<<experts, 32, 0, stream>>>(slots, offsets, descriptions, n);
    setup.close();
    if (status() != QW_OK) return QW_ECUDA;
    return dispatch(type, [&]<ggml_type kind> {
        return launch_indexed<kind>(pool, slot_bytes, packed, descriptions, output, m, n, k, tile_count, stream);
    });
}
}

int qw_mmq_pack_decode_q8(const float* x, void* packed, int k, int n, cudaStream_t stream) {
    pack_decode_q8<false><<<dim3(padded_k(k) / QK8_1_MMQ, n), QK8_1_MMQ, 0, stream>>>(
        x, static_cast<block_q8_1_mmq*>(packed), k, n, nullptr);
    return status();
}

int qw_mmq_pack_gdn_q8(const float* x, void* packed, int k, int n, QvDev* dev, cudaStream_t stream) {
    pack_decode_q8<true><<<dim3(padded_k(k) / QK8_1_MMQ, n), QK8_1_MMQ, 0, stream>>>(
        x, static_cast<block_q8_1_mmq*>(packed), k, n, dev);
    return status();
}

size_t qw_mmq_packed_bytes(int k, int n) {
    if (!valid_k(k) || n <= 0) return 0;
    return size_t(padded_k(k) / QK8_1_MMQ) * n * sizeof(block_q8_1_mmq);
}

size_t qw_mmq_tile_bytes(int n, int experts) {
    if (n <= 0 || experts <= 0) return 0;
    return size_t(n / expert_tile + experts) * sizeof(ggml_cuda_mm_id_tile_spec);
}

int qw_mmq_pack(int type, const float* x, const int32_t* rows, void* packed,
                 int k, int n, cudaStream_t stream) {
    if (!x || !packed || uintptr_t(x) % alignof(float4) || !valid_k(k) || n <= 0) return QW_EINVAL;
    const int padded = padded_k(k);
    constexpr int block = CUDA_QUANTIZE_BLOCK_SIZE_MMQ;
    const dim3 grid(n, (padded + 4 * block - 1) / (4 * block));
    return dispatch(type, [&]<ggml_type kind> {
        constexpr auto layout = kind == GGML_TYPE_Q4_K || kind == GGML_TYPE_Q5_K
            ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
        quantize_mmq_q8_1<float, layout, false><<<grid, block, 0, stream>>>(
            x, rows, packed, k, k, 0, 0, padded, n, 1, 0);
        return status();
    });
}

int qw_mmq(int type, const void* weights, const void* packed, float* output,
            int m, int n, int k, cudaStream_t stream) {
    if (!weights || !packed || !output || !valid_k(k) || m <= 0 || n <= 0) return QW_EINVAL;
    return dispatch(type, [&]<ggml_type kind> {
        if (m % 128) return dense<kind, small_tile, true>(weights, packed, output, m, n, k, stream);
        if (n <= small_tile) return dense<kind, small_tile, false>(weights, packed, output, m, n, k, stream);
        return dense<kind, dense_tile, false>(weights, packed, output, m, n, k, stream);
    });
}

int qw_mmq_ids(int type, const void* pool, size_t slot_bytes, const int32_t* slots,
                const int32_t* sorted_rows, const int32_t* offsets, const float* x,
                void* packed, void* tiles, float* output, int m, int n, int k,
                int experts, cudaStream_t stream) {
    if (!pool || !slot_bytes || !slots || !offsets || !tiles || !output ||
        m <= 0 || n <= 0 || experts <= 0 || experts > 256) return QW_EINVAL;
    const int encoded = qw_mmq_pack(type, x, sorted_rows, packed, k, n, stream);
    if (encoded != QW_OK) return encoded;
    return multiply_ids(type, pool, slot_bytes, slots, offsets, packed, tiles, output, m, n, k, experts, stream);
}

int qw_mmq_ids_q8k(int type, const void* pool, size_t slot_bytes, const int32_t* slots,
                    const int32_t* sorted_rows, const int32_t* offsets, const float* x,
                    void* packed, void* low_packed, void* tiles, float* output, float* correction, int m, int n, int k,
                    int experts, QvDev* dev, cudaStream_t stream, bool reuse_pack) {
    // A fully resident 8192-row batch can send all 65536 routes here.
    if (n <= 0) return QW_EINVAL;
    const int columns = n <= 65535 ? n : (n + 1) / 2;
    const dim3 grid(padded_k(k) / QK_K, columns, (n + columns - 1) / columns);
    auto* activation = static_cast<block_q8_1_mmq*>(packed);
    const bool half_scales = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
    // The single-buffer correction overwrites the high part, so it must pack again.
    qw19::Range packing("pack", k, n);
    if (!reuse_pack || (half_scales && !low_packed)) {
        if (half_scales && low_packed) {
            pack_routed_q8k<true, false, true><<<grid, QK_K, 0, stream>>>(
                x, sorted_rows, activation, k, n, dev, static_cast<block_q8_1_mmq*>(low_packed));
        } else if (half_scales) {
            pack_routed_q8k<true><<<grid, QK_K, 0, stream>>>(x, sorted_rows, activation, k, n, dev);
        } else {
            pack_routed_q8k<false><<<grid, QK_K, 0, stream>>>(x, sorted_rows, activation, k, n, dev);
        }
        if (status() != QW_OK) return QW_ECUDA;
    }
    packing.close();
    qw19::Range high("mmq_high", type, n);
    int result = multiply_ids(type, pool, slot_bytes, slots, offsets, packed, tiles, output, m, n, k, experts, stream);
    high.close();
    if (result != QW_OK || !half_scales) return result;
    // DS4 stores scale and scaled sum in FP16. Return the discarded parts for the caller's final sum.
    if (!low_packed) {
        qw19::Range repack("repack", k, n);
        pack_routed_q8k<true, true><<<grid, QK_K, 0, stream>>>(x, sorted_rows, activation, k, n, dev);
        result = status();
        if (result != QW_OK) return result;
        low_packed = packed;
    }
    qw19::Range low("mmq_low", type, n);
    return multiply_ids(type, pool, slot_bytes, slots, offsets, low_packed, tiles, correction, m, n, k, experts, stream);
}

int qw_mmq_time(int type, const void* weights, const void* packed, float* output,
                 int m, int n, int k, float* elapsed_us) {
    cudaStream_t stream{};
    if (!elapsed_us || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        return QW_EINVAL;
    }
    const auto launch = [&] { return qw_mmq(type, weights, packed, output, m, n, k, stream); };
    const int result = qw_time_graph(stream, launch, *elapsed_us, 250);
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    return result;
}
