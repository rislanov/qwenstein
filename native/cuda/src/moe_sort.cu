#include "moe_sort.cuh"
#include "expert_stream.cuh"

namespace {
constexpr int threads = QW_EXPERTS;
constexpr int warp = 32;
constexpr int warps = threads / warp;
constexpr int prefill_nt_default = 16;

__global__ void count_routes(const qw_route_observation* routes, int rows, int32_t* counts, const QvDev* dev) {
    if (dev->err != QW_OK) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * QW_ROUTED) {
        const int expert = routes[i / QW_ROUTED].expert[i % QW_ROUTED];
        atomicAdd(counts + expert, 1);
    }
}

__device__ int warp_prefix(int value) {
    const int lane = threadIdx.x % warp;
    for (int step = 1; step < warp; step *= 2) {
        const int previous = __shfl_up_sync(0xffffffffu, value, step);
        if (lane >= step) value += previous;
    }
    return value;
}

__global__ void group_routes(MoePrefillOrder order, const int32_t* slots, const QvDev* dev, int nt) {
    if (dev->err != QW_OK) return;
    const int expert = threadIdx.x;
    const int lane = expert % warp;
    const int group = expert / warp;
    const int count = order.counts[expert];
    const int local_end = warp_prefix(count);
    __shared__ int ends[warps];
    if (lane == warp - 1) ends[group] = local_end;
    __syncthreads();
    if (group == 0) {
        const int initial = lane < warps ? ends[lane] : 0;
        const int end = warp_prefix(initial);
        if (lane < warps) ends[lane] = end;
    }
    __syncthreads();

    const int offset = (group == 0 ? 0 : ends[group - 1]) + local_end - count;
    order.offsets[expert] = offset;
    order.cursors[expert] = offset;
    order.classes[expert] = slots[expert] >= 0 ? MoeResident : count <= nt ? MoeCpu : MoeStream;
    if (expert == QW_EXPERTS - 1) order.offsets[QW_EXPERTS] = offset + count;
}

__global__ void scatter_routes(const qw_route_observation* routes, int rows, MoePrefillOrder order,
                               const QvDev* dev) {
    if (dev->err != QW_OK) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * QW_ROUTED) {
        const int row = i / QW_ROUTED;
        const int expert = routes[row].expert[i % QW_ROUTED];
        const int destination = atomicAdd(order.cursors + expert, 1);
        order.sorted_rows[destination] = row;
        order.rank_to_sorted[i] = destination;
    }
}
}

int qw_prefill_cpu_threshold(const qw_ctx& ctx, int rows) {
    if (!qw_prefill_uses_jobs(&ctx, rows)) return moe_cpu_rows;
    return (ctx.config.flags & QW_FLAG_PREFILL_NT)
        ? (ctx.config.flags >> QW_PREFILL_NT_SHIFT) & QW_PREFILL_NT_MASK : prefill_nt_default;
}

int qw_sort_prefill_routes(qw_ctx& ctx, const qw_route_observation* routes, const int32_t* slots,
                            int rows, MoePrefillOrder order, int cpu_threshold) {
    if (!routes || !slots || rows < 1 || rows > prefill_joined_rows || !order.counts || !order.offsets ||
        !order.cursors || !order.sorted_rows || !order.rank_to_sorted || !order.classes) return QW_EINVAL;
    const auto stream = ctx.compute;
    if (cudaMemsetAsync(order.counts, 0, QW_EXPERTS * sizeof(int32_t), stream) != cudaSuccess) return QW_ECUDA;
    const int blocks = (rows * QW_ROUTED + threads - 1) / threads;
    count_routes<<<blocks, threads, 0, stream>>>(routes, rows, order.counts, ctx.dev);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    group_routes<<<1, threads, 0, stream>>>(order, slots, ctx.dev, cpu_threshold);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    scatter_routes<<<blocks, threads, 0, stream>>>(routes, rows, order, ctx.dev);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}
