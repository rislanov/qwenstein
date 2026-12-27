#pragma once

#include "common.cuh"

// The pinned x86 encoder rounds the multiplier and the stored scale separately.
// Each lane returns one code and the same stored scale and validity.
struct QvQ8Code {
    half scale;
    int8_t code;
    bool valid;
};

__device__ __forceinline__ QvQ8Code qw_encode_q8_0(float value) {
    constexpr unsigned full = 0xffffffffu;
    const float maximum = warp_reduce_max<32>(fabsf(value));
    const bool finite = !__any_sync(full, !isfinite(value));
    float inverse = 0.0f;
    if (threadIdx.x % 32 == 0 && maximum != 0.0f && maximum <= 65504.0f * 127.0f) {
        inverse = __fdiv_rn(127.0f, maximum);
    }
    inverse = __shfl_sync(full, inverse, 0);
    const bool valid = finite && maximum <= 65504.0f * 127.0f && isfinite(inverse);
    float scale = 0.0f;
    if (threadIdx.x % 32 == 0 && valid) scale = __fdiv_rn(maximum, 127.0f);
    const int code = valid ? __float2int_rn(__fmul_rn(value, inverse)) : 0;
    return {__float2half_rn(scale), static_cast<int8_t>(code), valid};
}
