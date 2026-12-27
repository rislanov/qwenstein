#pragma once

#include "moe.cuh"

struct Q8KCode {
    float scale;
    int8_t value;
};

// One CTA covers the 256-element Q8_K block and preserves its first signed peak.
__device__ inline Q8KCode quantize_expert_block(float value, QvDev* dev) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    constexpr uint32_t mask = 0xFFFFFFFFu;
    const bool finite = isfinite(value);
    const uint32_t abs_bits = finite ? __float_as_uint(fabsf(value)) : 0;
    const uint32_t warp_max = __reduce_max_sync(mask, abs_bits);
    const int peak_lane = __reduce_min_sync(mask, abs_bits == warp_max ? lane : 32);
    const float peak = __shfl_sync(mask, value, peak_lane);
    __shared__ uint32_t maxima[QK_K / 32];
    __shared__ float signed_peak[QK_K / 32];
    __shared__ float inverse, scale;
    if (lane == 0) {
        maxima[warp] = warp_max;
        signed_peak[warp] = peak;
    }
    const bool accepted = __syncthreads_and(finite);
    if (tid == 0) {
        int largest = 0;
        for (int i = 1; i < QK_K / 32; ++i) {
            if (maxima[i] > maxima[largest]) largest = i;
        }
        const float maximum = accepted ? signed_peak[largest] : 0.0f;
        inverse = maximum == 0.0f ? 0.0f : __fdiv_rn(-127.0f, maximum);
        if (!accepted || !isfinite(inverse)) {
            if (dev) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
            inverse = 0.0f;
        }
        scale = inverse == 0.0f ? 0.0f : __fdiv_rn(1.0f, inverse);
    }
    __syncthreads();
    const int q = inverse == 0.0f ? 0 : min(127, __float2int_rn(__fmul_rn(inverse, value)));
    return {scale, static_cast<int8_t>(q)};
}

// The indexed expert vec-dots read the signed codes and the low scale only.
// Keep that scale at one and apply the actual FP32 Q8_K scale at the dot.
__device__ inline void store_expert_codes(block_q8_1* unit, float& scale, Q8KCode q) {
    const int tid = threadIdx.x;
    const int lane = tid % QK8_1;
    auto& block = unit[tid / QK8_1];
    block.qs[lane] = q.value;
    if (lane == 0) block.ds = make_half2(1.0f, 0.0f);
    if (tid == 0) scale = q.scale;
}
