#pragma once

#include "qsa.cuh"

constexpr int qsa_select_threads = 1024;

struct QsaTopK {
    int hist[256];
    int eq_warp[qsa_select_threads / 32];
    int output[qsa_top];
    int need;
    int count;
    int eq_before;
    uint32_t prefix;
};

__device__ __forceinline__ uint32_t qsa_ordered(float x) {
    const uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

// The threshold's tie range is visited in input order. Sort the collected IDs
// for increasing KV addresses, independently of shared-atomic arrival order.
static __device__ void qsa_topk(const float* score, int n, QsaTopK& s, QvDev* dev) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    if (tid == 0) {
        s.prefix = 0;
        s.need = qsa_top;
        s.count = 0;
        s.eq_before = 0;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) s.hist[tid] = 0;
        __syncthreads();
        const uint32_t high = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        const uint32_t prefix = s.prefix;
        for (int base = 0; base < n; base += qsa_select_threads) {
            const int i = base + tid;
            const uint32_t key = i < n ? qsa_ordered(score[i]) : 0;
            const unsigned mask = __ballot_sync(0xffffffffu, i < n && (key & high) == prefix);
            if ((mask >> lane) & 1u) {
                const unsigned bucket = (key >> shift) & 255u;
                const unsigned peers = __match_any_sync(mask, bucket);
                if (__ffs(peers) - 1 == lane) atomicAdd(s.hist + bucket, __popc(peers));
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bucket = 255;
            while (bucket > 0 && s.hist[bucket] < s.need) s.need -= s.hist[bucket--];
            s.prefix |= static_cast<uint32_t>(bucket) << shift;
        }
        __syncthreads();
    }
    const uint32_t threshold = s.prefix;
    for (int base = 0; base < n; base += qsa_select_threads) {
        const int i = base + tid;
        const uint32_t key = i < n ? qsa_ordered(score[i]) : 0;
        const bool equal = i < n && key == threshold;
        const unsigned peers = __ballot_sync(0xffffffffu, equal);
        if (lane == 0) s.eq_warp[warp] = __popc(peers);
        __syncthreads();
        if (equal) {
            int preceding = s.eq_before + __popc(peers & ((1u << lane) - 1u));
            for (int w = 0; w < warp; ++w) preceding += s.eq_warp[w];
            if (preceding < s.need) s.output[atomicAdd(&s.count, 1)] = i;
        } else if (i < n && key > threshold) {
            s.output[atomicAdd(&s.count, 1)] = i;
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < qsa_select_threads / 32; ++w) s.eq_before += s.eq_warp[w];
        }
        __syncthreads();
    }
    if (s.count != qsa_top) {
        if (tid == 0) atomicCAS(&dev->err, QW_OK, QW_EFAILED);
        return;
    }
    for (int width = 2; width <= qsa_top; width *= 2) {
        for (int step = width / 2; step > 0; step /= 2) {
            const int other = tid ^ step;
            if (tid < qsa_top && other > tid) {
                const int a = s.output[tid];
                const int b = s.output[other];
                if ((a > b) == ((tid & width) == 0)) {
                    s.output[tid] = b;
                    s.output[other] = a;
                }
            }
            __syncthreads();
        }
    }
}
