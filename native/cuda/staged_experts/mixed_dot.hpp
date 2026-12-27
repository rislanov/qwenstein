#pragma once
#include "replay.hpp"

#ifdef __CUDACC__
#define MIXED_HD __host__ __device__ __forceinline__
#else
#define MIXED_HD inline
#endif

MIXED_HD int packed_byte(uint32_t word, int i) {
    return int((word >> (8*i)) & 255u);
}

MIXED_HD int byte_at(const uint32_t * words, int i) {
    return packed_byte(words[i/4],i%4);
}

MIXED_HD int signed_byte(int value) { return (value ^ 0x80) - 0x80; }
MIXED_HD int signed_half(uint32_t value) { return int((value & 0xffffu) ^ 0x8000u) - 0x8000; }

MIXED_HD int scale6(const uint32_t * fields, int group) {
    return group < 4 ? byte_at(fields,group) & 63
        : (byte_at(fields,group+4) & 15) | ((byte_at(fields,group-4) >> 6) << 4);
}

MIXED_HD int min6(const uint32_t * fields, int group) {
    return group < 4 ? byte_at(fields,group+4) & 63
        : (byte_at(fields,group+4) >> 4) | ((byte_at(fields,group) >> 6) << 4);
}

// A Q6_K row holds two 210-byte blocks. The second starts in a high halfword.
MIXED_HD uint32_t q6_word(const uint32_t * row, int block, int word) {
    return block==0 ? row[word] : (row[52+word] >> 16) | (row[53+word] << 16);
}

MIXED_HD int q6_scale(const uint32_t * row, int block, int group16) {
    return signed_byte(packed_byte(q6_word(row,block,48+group16/4),group16%4));
}

MIXED_HD int dot4(uint32_t codes,uint32_t activation) {
#if defined(__CUDA_ARCH__)
    return __dp4a(int(codes),int(activation),0);
#else
    int sum=0;
    for (int i=0;i<4;++i) sum+=packed_byte(codes,i)*signed_byte(packed_byte(activation,i));
    return sum;
#endif
}

template<Quant Kind>
constexpr int block_words = Kind == Quant::q4 ? 36 : 44;

struct DotPair { int first, second; };

template<Quant Kind,bool Pair>
MIXED_HD DotPair block_dots(const uint32_t * row, int block, const uint32_t * x,
                           const uint32_t * y, int lane) {
    DotPair sums{};
    if constexpr (Kind==Quant::q6) {
#if defined(__CUDA_ARCH__)
        #pragma unroll
#endif
        for (int group=0;group<8;++group) {
            const int pair32=group%4;
            const int chunk=group/4;
            const uint32_t low=q6_word(row,block,16*chunk+8*(pair32%2)+lane);
            const uint32_t high=q6_word(row,block,32+8*chunk+lane);
            const uint32_t codes=((low >> (4*(pair32/2))) & 0x0f0f0f0fu) |
                (((high >> (2*pair32)) & 0x03030303u)<<4);
            const int factor=q6_scale(row,block,2*group+(lane>=4));
            sums.first+=factor*dot4(codes,x[1+8*group+lane]);
            if constexpr (Pair) sums.second+=factor*dot4(codes,y[1+8*group+lane]);
        }
        // Match the AVX2 per-lane correction from two consecutive Q8_K 16-value sums.
        const int s0=q6_scale(row,block,2*lane);
        const int s1=q6_scale(row,block,2*lane+1);
        const uint32_t xsum=x[65+lane];
        sums.first-=32*(s0*signed_half(xsum)+s1*signed_half(xsum>>16));
        if constexpr (Pair) {
            const uint32_t ysum=y[65+lane];
            sums.second-=32*(s0*signed_half(ysum)+s1*signed_half(ysum>>16));
        }
    } else {
        const auto * w=row+block*block_words<Kind>;
#if defined(__CUDA_ARCH__)
        #pragma unroll
#endif
        for (int group=0;group<8;++group) {
            constexpr int start = Kind==Quant::q4 ? 4 : 12;
            uint32_t codes=(w[start+8*(group/2)+lane]>>(4*(group%2)))&0x0f0f0f0fu;
            if constexpr (Kind==Quant::q5) codes|=((w[4+lane]>>group)&0x01010101u)<<4;
            const int factor=scale6(w+1,group);
            sums.first+=factor*dot4(codes,x[1+8*group+lane]);
            if constexpr (Pair) sums.second+=factor*dot4(codes,y[1+8*group+lane]);
        }
    }
    return sums;
}

template<Quant Kind>
MIXED_HD int block_dot(const uint32_t * w, int block, const uint32_t * x, int lane) {
    return block_dots<Kind,false>(w,block,x,nullptr,lane).first;
}

template<Quant Kind>
MIXED_HD int block_min(const uint32_t * row, int block, const uint32_t * x, int lane) {
    const auto * fields=row+block*block_words<Kind>+1;
    const int group=Kind==Quant::q4 ? 2*(lane&3) : lane;
    const uint32_t first=x[65+group];
    int m=min6(fields,group)*(signed_half(first)+signed_half(first>>16));
    if constexpr (Kind==Quant::q4) {
        const uint32_t second=x[66+group];
        m+=min6(fields,group+1)*(signed_half(second)+signed_half(second>>16));
    }
    return m;
}

template<Quant Kind>
MIXED_HD uint16_t weight_scale(const uint32_t * row, int block) {
    if constexpr (Kind==Quant::q6) return uint16_t(block==0 ? row[52] : row[104] >> 16);
    else return uint16_t(row[block*block_words<Kind>]);
}

template<Quant Kind>
MIXED_HD uint16_t minimum_scale(const uint32_t * row, int block) {
    return uint16_t(row[block*block_words<Kind>] >> 16);
}
