#pragma once

#include "mixed_dot.hpp"
#include <cuda_fp16.h>

namespace staged_row_device {
constexpr int lanes = 8;

__device__ __forceinline__ int unpack_iq(uint32_t nibbles) {
    const uint32_t k = nibbles & 0x07070707u;
    const uint32_t ix = (k&7u) | ((k>>4)&0x70u) | ((k>>8)&0x700u) | ((k>>12)&0x7000u);
    const uint32_t high = ((nibbles>>3)&0x01010101u)*255u;
    const uint32_t lo = __byte_perm(0xbfad9881u,0xf6eaddcfu,ix);
    const uint32_t hi = __byte_perm(0x26190d01u,0x71594535u,ix);
    return int(lo ^ ((lo^hi)&high));
}

__device__ __forceinline__ float hsum(float value) {
    const float halves = __fadd_rn(__shfl_xor_sync(0xffffffffu,value,4,lanes),value);
    const float pairs = __fadd_rn(halves,__shfl_xor_sync(0xffffffffu,halves,2,lanes));
    return __fadd_rn(pairs,__shfl_xor_sync(0xffffffffu,pairs,1,lanes));
}

template<bool Pair>
__device__ __forceinline__ void iq_row(const uint32_t * weight, const uint32_t * first,
                                        const uint32_t * second, int lane, float & a, float & b) {
    a = b = 0.0f;
    #pragma unroll 2
    for (int block = 0; block < 8; ++block) {
        const auto * w = weight + block*iq_words;
        const auto * x = first + block*q8_words;
        const auto * y = second + block*q8_words;
        int sum_first = 0, sum_second = 0;
        #pragma unroll
        for (int group = 0; group < 8; ++group) {
            const auto bits = w[2 + 4*group + (lane&3)] >> (4*(lane>>2));
            const int codes = unpack_iq(bits);
            const int scale = int(((w[1]>>(4*group))&15u) | ((w[0]>>(12+2*group))&48u)) - 32;
            sum_first += scale*__dp4a(codes,int(x[1+8*group+lane]),0);
            if constexpr (Pair) sum_second += scale*__dp4a(codes,int(y[1+8*group+lane]),0);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(w[0])));
        a = __fmaf_rn(__fmul_rn(d,__uint_as_float(x[0])),__int2float_rn(sum_first),a);
        if constexpr (Pair) b = __fmaf_rn(__fmul_rn(d,__uint_as_float(y[0])),__int2float_rn(sum_second),b);
    }
    a = hsum(a);
    if constexpr (Pair) b = hsum(b);
}

template<Quant Kind>
__device__ __forceinline__ float add_minimum(const uint32_t * weight,const uint32_t * input,int block,
                                            int lane,float dmin,float accumulated) {
    int m=block_min<Kind>(weight,block,input,lane);
    const float factor=__fmul_rn(-__uint_as_float(input[0]),dmin);
    if constexpr (Kind==Quant::q4) return __fmaf_rn(factor,__int2float_rn(m),accumulated);
    m+=__shfl_xor_sync(0xffffffffu,m,4,lanes);
    m+=__shfl_xor_sync(0xffffffffu,m,2,lanes);
    m+=__shfl_xor_sync(0xffffffffu,m,1,lanes);
    return __fadd_rn(accumulated,__fmul_rn(factor,__int2float_rn(m)));
}

template<Quant Kind>
__device__ __forceinline__ float add_reduced_minimum(float main,float minimum) {
    if constexpr (Kind==Quant::q6) return main;
    if constexpr (Kind==Quant::q4) {
        const float pair=__fadd_rn(minimum,__shfl_xor_sync(0xffffffffu,minimum,2,lanes));
        minimum=__fadd_rn(pair,__shfl_xor_sync(0xffffffffu,pair,1,lanes));
    }
    return __fadd_rn(main,minimum);
}

template<Quant Kind,int Blocks,bool Pair>
__device__ __forceinline__ void packed_row(const uint32_t * weight,const uint32_t * first,
                                          const uint32_t * second,int lane,float & a,float & b) {
    a=b=0.0f;
    float min_first=0.0f,min_second=0.0f;
    #pragma unroll 2
    for (int block=0;block<Blocks;++block) {
        const auto * x=first+block*q8_words;
        const auto * y=second+block*q8_words;
        const auto sums=block_dots<Kind,Pair>(weight,block,x,y,lane);
        const float d=__half2float(__ushort_as_half(weight_scale<Kind>(weight,block)));
        a=__fmaf_rn(__fmul_rn(__uint_as_float(x[0]),d),__int2float_rn(sums.first),a);
        if constexpr (Pair) b=__fmaf_rn(__fmul_rn(__uint_as_float(y[0]),d),__int2float_rn(sums.second),b);
        if constexpr (Kind!=Quant::q6) {
            const float dm=__half2float(__ushort_as_half(minimum_scale<Kind>(weight,block)));
            min_first=add_minimum<Kind>(weight,x,block,lane,dm,min_first);
            if constexpr (Pair) min_second=add_minimum<Kind>(weight,y,block,lane,dm,min_second);
        }
    }
    a=add_reduced_minimum<Kind>(hsum(a),min_first);
    if constexpr (Pair) b=add_reduced_minimum<Kind>(hsum(b),min_second);
}

// Scalar CUDA translation of the pinned GGML AVX2/FMA exponential in vec.h.
// The underlying Arm Optimized Routines polynomial is MIT licensed.
// Copyright (c) 2019, Arm Limited.
// Copyright (c) 2023-2026 The ggml authors.
__device__ __forceinline__ float hc_pinned_exp(float x) {
    constexpr float r = 0x1.8p23f;
    const float z = __fmaf_rn(x, 0x1.715476p+0f, r);
    const float n = __fsub_rn(z, r);
    const float b = __fmaf_rn(-n, 0x1.7f7d1cp-20f,
                               __fmaf_rn(-n, 0x1.62e4p-1f, x));
    const uint32_t exponent = __float_as_uint(z) << 23;
    const float k = __uint_as_float(exponent + 0x3f800000u);
    const float u = __fmul_rn(b, b);
    const float j = __fmaf_rn(__fmaf_rn(__fmaf_rn(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                        __fmaf_rn(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                              u, __fmul_rn(0x1.ffffecp-1f, b));
    const float abs_n = fabsf(n);
    if (abs_n > 126.0f) {
        const uint32_t g = n <= 0.0f ? 0x82000000u : 0;
        const float s1 = __uint_as_float(g + 0x7f000000u);
        if (abs_n > 192.0f) return __fmul_rn(s1, s1);
        const float s2 = __uint_as_float(exponent - g);
        return __fmul_rn(__fmaf_rn(s2, j, s2), s1);
    }
    return __fmaf_rn(j, k, k);
}

}
