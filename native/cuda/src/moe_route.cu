#include "moe.cuh"
#include "moe_quant.cuh"
#include "mmvq.h"

namespace {
constexpr int warps = QW_EXPERTS / 32;
constexpr int ranked = route_count + 1; // The ninth score provides the D.1 boundary diagnostic.
static_assert(route_count == QW_ROUTED);

__device__ uint64_t best_key(uint64_t key) {
    for (int step = 16; step > 0; step >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(key), step);
        key = key > other ? key : other;
    }
    return key;
}

__device__ float score(uint64_t key) { return __uint_as_float(static_cast<uint32_t>(key >> 32)); }
__device__ uint16_t expert(uint64_t key) { return static_cast<uint16_t>(255 - (key & 255)); }

template<bool resident = false>
__global__ void k_route(const float* logits, qw_route_observation* columns, int layer,
                        const int32_t* tables, QvDev* dev, bool capture) {
    const int col = blockIdx.x;
    const int id = threadIdx.x;
    const int warp = id / 32;
    const int lane = id % 32;
    auto& result = columns[col];
    const float logit = logits[col * QW_EXPERTS + id];
    if (__syncthreads_or(!isfinite(logit))) {
        if (id == 0) {
            atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
            result.n_miss = 0;
            result.boundary_gap = 0.0f;
            if (col == 0) dev->n_miss_cur = 0;
            for (int rank = 0; rank < route_count; ++rank) {
                result.expert[rank] = 0;
                result.weight[rank] = 0.0f;
                result.slot[rank] = -1;
                result.missed[rank] = 0;
            }
        }
        return;
    }
    __shared__ float maxima[warps];
    __shared__ double sums[warps];
    __shared__ float scale;
    __shared__ uint64_t shortlist[warps * ranked];
    __shared__ uint64_t winners[ranked];
    const float local_max = warp_reduce_max<32>(logit);
    if (lane == 0) maxima[warp] = local_max;
    __syncthreads();
    float global_max = maxima[0];
    for (int i = 1; i < warps; ++i) global_max = fmaxf(global_max, maxima[i]);
    const float term = expf(logit - global_max);
    double sum = term;
    for (int step = 16; step > 0; step >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, step);
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    if (id == 0) {
        double denominator = sums[0];
        for (int i = 1; i < warps; ++i) denominator += sums[i];
        scale = static_cast<float>(1.0 / denominator);
    }
    __syncthreads();
    const float p = term * scale;
    uint64_t key = (static_cast<uint64_t>(__float_as_uint(p)) << 32) | (255 - id);
    for (int rank = 0; rank < ranked; ++rank) {
        const uint64_t best = best_key(key);
        if (lane == 0) shortlist[warp * ranked + rank] = best;
        if (key == best) key = 0;
    }
    __syncthreads();
    if (warp == 0) {
        uint64_t keys[3] = {shortlist[lane], shortlist[lane + 32],
                            lane + 64 < warps * ranked ? shortlist[lane + 64] : 0};
        for (int rank = 0; rank < ranked; ++rank) {
            const uint64_t a = keys[0] > keys[1] ? keys[0] : keys[1];
            const uint64_t best = best_key(a > keys[2] ? a : keys[2]);
            if (lane == rank) winners[rank] = best;
            for (uint64_t& candidate : keys) {
                if (candidate == best) candidate = 0;
            }
        }
    }
    __syncthreads();
    if (id == 0) {
        double mass = 0.0;
        for (int rank = 0; rank < route_count; ++rank) mass += score(winners[rank]);
        const float normalizer = fmaxf(static_cast<float>(mass), 0x1p-14f);
        const int32_t* slots = nullptr;
        if constexpr (!resident) slots = tables + (dev->slot_gen * QW_LAYERS + layer) * QW_EXPERTS;
        uint32_t n_miss = 0;
        auto* counts = dev->route_counts;
        for (int rank = 0; rank < route_count; ++rank) {
            const uint16_t e = expert(winners[rank]);
            result.expert[rank] = e;
            if (counts) atomicAdd(counts + layer * QW_EXPERTS + e, 1u);
            if (capture) {
                auto* routes = reinterpret_cast<uint8_t*>(dev->routes);
                routes[layer * QW_ROUTED + rank] = static_cast<uint8_t>(e);
            }
            result.weight[rank] = score(winners[rank]) / normalizer;
            const int32_t slot = resident ? int32_t(e) : slots[e];
            result.slot[rank] = slot;
            if (slot < 0) result.missed[n_miss++] = e;
        }
        for (uint32_t i = n_miss; i < route_count; ++i) result.missed[i] = 0;
        result.n_miss = n_miss;
        result.boundary_gap = score(winners[route_count - 1]) - score(winners[route_count]);
        if (col == 0) dev->n_miss_cur = n_miss;
    }
}

__global__ void k_route_pack(RouteScratch* s, const float* mixed, QvDev* dev) {
    const int col = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const float* block = mixed + col * moe_width + blockIdx.x * QK_K;
    const Q8KCode q = quantize_expert_block(block[tid], dev);
    store_expert_codes(s->unit[col] + blockIdx.x * (QK_K / QK8_1), s->scale[col][blockIdx.x], q);
    auto& out = s->activation[col][blockIdx.x];
    if (tid == 0) out.d = q.scale;
    out.qs[tid] = q.value;
    const int sum = __reduce_add_sync(lane < 16 ? 0x0000FFFFu : 0xFFFF0000u, static_cast<int>(q.value));
    if (tid % 16 == 0) out.bsums[tid / 16] = static_cast<int16_t>(sum);
}
}

int qw_launch_route(qw_ctx& ctx, RouteScratch* s, const float* mixed, int layer, int k) {
    if (!ctx.published || layer < 0 || layer >= QW_LAYERS || k < 1 || k > moe_window) return QW_EINVAL;
    return qw_route_rows(ctx, s->logits[0], s->columns, mixed, layer, k, ctx.capture_routes && k == 1);
}

int qw_route_rows(qw_ctx& ctx, float* logits, qw_route_observation* columns, const float* mixed, int layer,
                   int k, bool capture) {
    const int projection = qw_gemv_f32(static_cast<const float*>(ctx.dense[layer + 1][Router]), mixed,
        logits, moe_width, QW_EXPERTS, k, ctx.compute);
    if (projection != QW_OK) return projection;
    k_route<><<<k, QW_EXPERTS, 0, ctx.compute>>>(
        logits, columns, layer, ctx.slot_table, ctx.dev, capture);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_launch_route_pack(qw_ctx& ctx, RouteScratch* s, const float* mixed, int k) {
    if (k < 1 || k > moe_window) return QW_EINVAL;
    static_assert(sizeof(block_q8_K) == 292);
    k_route_pack<<<dim3(moe_width / QK_K, k), QK_K, 0, ctx.compute>>>(s, mixed, ctx.dev);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}
