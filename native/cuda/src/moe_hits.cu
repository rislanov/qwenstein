#include "moe_quant.cuh"
#include "../staged_experts/row_device.cuh"
#include "ggml-mmvq.inc"
#include "mmvq.h"

namespace {
constexpr int warp_size = 32;
constexpr int rows_per_block = 2;
constexpr int scalar_warps = 4;
constexpr int threads = 128;
enum class Plane { Gate, Up, Down };

template<ggml_type type, int in>
__device__ __forceinline__ float2 indexed_pair(const uint8_t* matrix, const block_q8_1* activation,
                                               const float* scale, int row, int lane) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    static_assert(qk == QK_K);
    constexpr int row_blocks = in / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr auto dot = get_vec_dot_q_cuda(type);
    const int kqs = vdr * (lane % (qi / vdr));
    float first = 0.0f, second = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < row_blocks; kbx += blocks_per_iter) {
        const auto* a = activation + kbx * (qk / QK8_1);
        const int w = row * row_blocks + kbx;
        const float d = scale[kbx];
        first += __fmul_rn(dot(matrix, a, w, kqs), d);
        second += __fmul_rn(dot(matrix, a, w + row_blocks, kqs), d);
    }
    return make_float2(warp_reduce_sum<warp_size, true>(first), warp_reduce_sum<warp_size>(second));
}

template<ggml_type type, bool down, bool scalar>
__global__ void k_indexed_slot(const uint8_t* pool, size_t slot_bytes, size_t plane_offset,
                              const uint8_t* mapped_layer, const qw_route_observation* routes, const block_q8_1* xq,
                              const float* scales, float* output) {
    constexpr int in = down ? expert_hidden : moe_width;
    constexpr int out = down ? moe_width : expert_hidden;
    const int rank = blockIdx.y;
    const int col = scalar ? 0 : threadIdx.y;
    const int lane = threadIdx.x;
    const int sub = scalar ? rank : rank * blockDim.y + col;
    const int row = (scalar ? blockIdx.x * scalar_warps + threadIdx.y : blockIdx.x) * rows_per_block;
    float* dst = output + sub * out + row;
    const int slot = routes[col].slot[rank];
    const bool mapped = slot == baseline_mapped_slot && mapped_layer;
    if (slot < 0 && !mapped) {
        if (lane < rows_per_block) dst[lane] = 0.0f;
        return;
    }
    const uint8_t* matrix = mapped
        ? mapped_layer + size_t(routes[col].expert[rank]) * slot_bytes + plane_offset
        : pool + size_t(slot) * slot_bytes + plane_offset;
    const int input_col = down ? sub : col;
    const block_q8_1* activation = xq + input_col * (in / QK8_1);
    const float* scale = scales + input_col * (in / QK_K);
    const float2 value = indexed_pair<type, in>(matrix, activation, scale, row, lane);
    if (lane == 0) dst[0] = value.x;
    if (lane == 1) dst[1] = value.y;
}

template<ggml_type type, bool down>
int indexed_plane(const uint8_t* pool, size_t slot_bytes, size_t plane_offset, const uint8_t* mapped_layer,
                  const qw_route_observation* selected,
                  const block_q8_1* xq, const float* scale, float* out, int k, cudaStream_t stream) {
    constexpr int cols = down ? moe_width : expert_hidden;
    if (k == 1) {
        k_indexed_slot<type, down, true><<<dim3(cols / (rows_per_block * scalar_warps), route_count),
            dim3(warp_size, scalar_warps), 0, stream>>>(
            pool, slot_bytes, plane_offset, mapped_layer, selected, xq, scale, out);
    } else {
        k_indexed_slot<type, down, false><<<dim3(cols / rows_per_block, route_count), dim3(warp_size, k), 0, stream>>>(
            pool, slot_bytes, plane_offset, mapped_layer, selected, xq, scale, out);
    }
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

template<ggml_type type, bool down>
int indexed(qw_ctx& ctx, const uint8_t* mapped_layer, const qw_route_observation* selected, const block_q8_1* xq, const float* scale, float* out,
             int pool, size_t plane_offset, int k) {
    return indexed_plane<type, down>(ctx.pool[pool], qw_slot_bytes(pool), plane_offset,
        mapped_layer, selected, xq, scale, out, k, ctx.compute);
}

int project(qw_ctx& ctx, const uint8_t* mapped_layer, const qw_route_observation* selected, const block_q8_1* xq, const float* scale, float* out, int pool,
             Plane plane, int k) {
    if (plane == Plane::Down) {
        const size_t offset = 2 * QW_GATE_BYTES[pool];
        return pool == 2 ? indexed<GGML_TYPE_Q6_K, true>(ctx, mapped_layer, selected, xq, scale, out, pool, offset, k)
                         : indexed<GGML_TYPE_Q5_K, true>(ctx, mapped_layer, selected, xq, scale, out, pool, offset, k);
    }
    const size_t offset = plane == Plane::Up ? QW_GATE_BYTES[pool] : 0;
    switch (pool) {
        case 0: return indexed<GGML_TYPE_IQ4_XS, false>(ctx, mapped_layer, selected, xq, scale, out, pool, offset, k);
        case 1: return indexed<GGML_TYPE_Q4_K, false>(ctx, mapped_layer, selected, xq, scale, out, pool, offset, k);
        case 2: return indexed<GGML_TYPE_Q5_K, false>(ctx, mapped_layer, selected, xq, scale, out, pool, offset, k);
        default: return QW_EINVAL;
    }
}

__global__ void k_hit_activate(HitScratch* s, QvDev* dev) {
    const int i = blockIdx.x * QK_K + threadIdx.x;
    const int sub = blockIdx.y;
    const float g = s->gate[sub][i];
    const float v = __fmul_rn(__fdiv_rn(g, 1.0f + expf(-g)), s->up[sub][i]);
    const Q8KCode q = quantize_expert_block(v, dev);
    store_expert_codes(s->indexed.codes[sub] + blockIdx.x * (QK_K / QK8_1), s->indexed.scale[sub][blockIdx.x], q);
}

const uint8_t* mapped_reference_layer(const qw_ctx& ctx, int layer) {
    if (!ctx.baseline_host_experts_device) return nullptr;
    const size_t prior_layers = size_t(layer < 8 ? layer : 8) * qw_slot_bytes(0) +
        size_t(layer < 8 ? 0 : layer < 32 ? layer - 8 : 24) * qw_slot_bytes(1) +
        size_t(layer < 32 ? 0 : layer - 32) * qw_slot_bytes(2);
    return ctx.baseline_host_experts_device + prior_layers * QW_EXPERTS;
}

__global__ void k_stage_mapped_reference(const uint8_t* mapped_layer, uint8_t* staging,
                                          size_t slot_bytes, const RouteScratch* route) {
    const auto& selected = route->columns[baseline_gpu_column];
    const int rank = blockIdx.y;
    if (selected.slot[rank] != baseline_mapped_slot) return;
    const auto* source = reinterpret_cast<const uint4*>(mapped_layer + size_t(selected.expert[rank]) * slot_bytes);
    auto* target = reinterpret_cast<uint4*>(staging + size_t(rank) * slot_bytes);
    const size_t count = slot_bytes / sizeof(uint4);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        target[i] = source[i];
    }
}

template<ggml_type legacy, Quant exact, bool down>
__global__ void k_project_baseline(const uint8_t* pool, size_t slot_bytes, size_t gate_bytes,
                                   const uint8_t* staged,
                                   const RouteScratch* route, HitScratch* scratch) {
    constexpr int in = down ? expert_hidden : moe_width;
    constexpr int out = down ? moe_width : expert_hidden;
    constexpr int blocks = in / QK_K;
    constexpr int row_bytes = block_bytes(exact) * blocks;
    const int rank = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = (blockIdx.x * scalar_warps + threadIdx.y) * rows_per_block;
    const int old_slot = route->columns[baseline_gpu_column].slot[rank];
    const bool mapped = old_slot == baseline_mapped_slot && staged;
    const bool legacy_gpu = old_slot >= 0 || mapped;
    const int slot = legacy_gpu ? old_slot : route->columns[baseline_cpu_column].slot[rank];
    float* dst = (down ? scratch->out[rank] : blockIdx.z == 0 ? scratch->gate[rank] : scratch->up[rank]) + row;
    if (slot < 0 && !mapped) {
        if (lane < rows_per_block) dst[lane] = 0.0f;
        return;
    }
    const size_t offset = gate_bytes * (down ? 2 : blockIdx.z);
    const uint8_t* matrix = mapped
        ? staged + size_t(rank) * slot_bytes + offset
        : pool + size_t(slot) * slot_bytes + offset;
    if (legacy_gpu) {
        const auto* input = down ? scratch->baseline_activation.codes[rank] : route->unit[0];
        const auto* scale = down ? scratch->baseline_activation.scale[rank] : route->scale[0];
        const float2 result = indexed_pair<legacy, in>(matrix, input, scale, row, lane);
        if (lane == 0) dst[0] = result.x;
        if (lane == 1) dst[1] = result.y;
        return;
    }
    const auto* input = reinterpret_cast<const uint32_t*>(
        down ? scratch->baseline_activation.exact[rank] : route->activation[0]);
    constexpr int exact_lanes = staged_row_device::lanes;
    static_assert(warp_size % (rows_per_block * exact_lanes) == 0);
    const int lane_local = lane % exact_lanes;
    const int subrow = (lane / exact_lanes) % rows_per_block;
    const auto* weights = reinterpret_cast<const uint32_t*>(matrix + (row + subrow) * row_bytes);
    float result, unused;
    if constexpr (exact == Quant::iq4) {
        staged_row_device::iq_row<false>(weights, input, input, lane_local, result, unused);
    } else {
        staged_row_device::packed_row<exact, blocks, false>(weights, input, input, lane_local, result, unused);
    }
    // Keep every subgroup active for the full-mask shuffle. The first two groups own the rows.
    if (lane_local == 0 && lane < rows_per_block * exact_lanes) dst[subrow] = result;
}

__global__ void k_activate_baseline(const RouteScratch* route, HitScratch* s, QvDev* dev) {
    const int rank = blockIdx.y;
    const int tid = threadIdx.x;
    const int i = blockIdx.x * QK_K + tid;
    const float gate = s->gate[rank][i];
    if (route->columns[baseline_gpu_column].slot[rank] != -1) {
        const float value = __fmul_rn(__fdiv_rn(gate, 1.0f + expf(-gate)), s->up[rank][i]);
        const Q8KCode q = quantize_expert_block(value, dev);
        store_expert_codes(s->baseline_activation.codes[rank] + blockIdx.x * (QK_K / QK8_1),
                           s->baseline_activation.scale[rank][blockIdx.x], q);
        return;
    }
    if (route->columns[baseline_cpu_column].slot[rank] < 0) return;
    const float denom = __fadd_rn(1.0f, staged_row_device::hc_pinned_exp(__fsub_rn(0.0f, gate)));
    const float value = __fmul_rn(__fdiv_rn(gate, denom), s->up[rank][i]);
    const auto q = quantize_expert_block(value, dev);
    auto& packed = s->baseline_activation.exact[rank][blockIdx.x];
    if (tid == 0) packed.d = q.scale;
    packed.qs[tid] = q.value;
    const int sum = __reduce_add_sync(tid % 32 < 16 ? 0x0000FFFFu : 0xFFFF0000u, int(q.value));
    if (tid % 16 == 0) packed.bsums[tid / 16] = static_cast<int16_t>(sum);
}

template<ggml_type legacy, Quant exact, bool down>
int launch_baseline_projection(qw_ctx& ctx, HitScratch* s, const RouteScratch* route, int pool) {
    constexpr int out = down ? moe_width : expert_hidden;
    k_project_baseline<legacy, exact, down><<<dim3(out / (rows_per_block * scalar_warps), route_count, down ? 1 : 2),
        dim3(warp_size, scalar_warps), 0, ctx.compute>>>(
            ctx.pool[pool], qw_slot_bytes(pool), QW_GATE_BYTES[pool], ctx.baseline_mapped_staging, route, s);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

__global__ void k_hit_sum(const RouteScratch* routes, HitScratch* s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    float total = 0.0f;
    for (int rank = 0; rank < route_count; ++rank) {
        const float result = s->out[rank * gridDim.y + col][i];
        total = __fadd_rn(total, __fmul_rn(result, routes->columns[col].weight[rank]));
    }
    s->weighted[col][i] = total;
}
}

int qw_launch_hits(qw_ctx& ctx, HitScratch* s, const RouteScratch* route, int layer, int k,
                    const qw_route_observation* selected) {
    if (!selected) selected = route->columns;
    if (layer < 0 || layer >= QW_LAYERS || k < 1 || k > moe_window) return QW_EINVAL;
    const int pool = layer < 8 ? 0 : layer < 32 ? 1 : 2;
    const uint8_t* mapped_layer = (k > 1 || selected == &route->columns[baseline_gpu_column])
        ? mapped_reference_layer(ctx, layer) : nullptr;
    int status = project(ctx, mapped_layer, selected, route->unit[0], route->scale[0], &s->gate[0][0], pool, Plane::Gate, k);
    if (status != QW_OK) return status;
    status = project(ctx, mapped_layer, selected, route->unit[0], route->scale[0], &s->up[0][0], pool, Plane::Up, k);
    if (status != QW_OK) return status;
    k_hit_activate<<<dim3(expert_hidden / QK_K, route_count * k), QK_K, 0, ctx.compute>>>(s, ctx.dev);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    status = project(ctx, mapped_layer, selected, s->indexed.codes[0], s->indexed.scale[0], &s->out[0][0], pool, Plane::Down, k);
    if (status != QW_OK) return status;
    k_hit_sum<<<dim3(moe_width / threads, k), threads, 0, ctx.compute>>>(route, s);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_launch_baseline_hits(qw_ctx& ctx, HitScratch* s, const RouteScratch* route, int layer) {
    if (layer < 0 || layer >= QW_LAYERS) return QW_EINVAL;
    const int pool = layer < 8 ? 0 : layer < 32 ? 1 : 2;
    const uint8_t* mapped_layer = mapped_reference_layer(ctx, layer);
    if (mapped_layer) {
        constexpr int copy_blocks_per_rank = 16;
        constexpr int copy_threads = 256;
        const size_t stride = qw_slot_bytes(pool);
        if (stride % sizeof(uint4) != 0 || stride > qw_slot_bytes(2)) return QW_EINVAL;
        k_stage_mapped_reference<<<dim3(copy_blocks_per_rank, route_count), copy_threads, 0, ctx.compute>>>(
            mapped_layer, ctx.baseline_mapped_staging, stride, route);
        if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    }
    const int status = pool == 0 ? launch_baseline_projection<GGML_TYPE_IQ4_XS, Quant::iq4, false>(ctx, s, route, pool)
        : pool == 1 ? launch_baseline_projection<GGML_TYPE_Q4_K, Quant::q4, false>(ctx, s, route, pool)
                    : launch_baseline_projection<GGML_TYPE_Q5_K, Quant::q5, false>(ctx, s, route, pool);
    if (status != QW_OK) return status;
    k_activate_baseline<<<dim3(expert_hidden / QK_K, route_count), QK_K, 0, ctx.compute>>>(route, s, ctx.dev);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    return pool == 2 ? launch_baseline_projection<GGML_TYPE_Q6_K, Quant::q6, true>(ctx, s, route, pool)
                     : launch_baseline_projection<GGML_TYPE_Q5_K, Quant::q5, true>(ctx, s, route, pool);
}

int qw_check_indexed(qw_ctx& ctx, MoeScratch* s, int layer, qw_indexed_comparison& result) {
    const int pool = layer < 8 ? 0 : layer < 32 ? 1 : 2;
    if (ctx.budget.slots_per_pool[pool] < 2) return QW_EINVAL;
    const auto stream = ctx.compute;
    qw_route_observation ranks{};
    const int32_t ids[route_count] = {1, -1, 0, 1, 0, -1, 1, 0};
    for (int rank = 0; rank < route_count; ++rank) ranks.slot[rank] = ids[rank];
    auto fenced_error = [&] { cudaStreamSynchronize(stream); return QW_ECUDA; };
    if (qw_launch_route_pack(ctx, &s->route, s->mixed[0], 1) != QW_OK ||
        cudaMemcpyAsync(s->route.columns, &ranks, sizeof(ranks), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemsetAsync(&s->route.columns[1].slot[0], 0, sizeof(int32_t), stream) != cudaSuccess) return fenced_error();

    // The synthetic diagnostic input has exact positive scale one in every
    // block. Assign distinct slices to down ranks to check activation addressing.
    for (int rank = 0; rank < route_count; ++rank) {
        const int block = rank % (moe_width / QK_K - 1);
        const auto* unit = s->route.unit[0] + block * (QK_K / QK8_1);
        if (cudaMemcpyAsync(s->hit.indexed.codes[rank], unit, sizeof(s->hit.indexed.codes[0]),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(s->hit.indexed.scale[rank], s->route.scale[0] + block, sizeof(s->hit.indexed.scale[0]),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return fenced_error();
    }
    const int types[] = {GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K};
    const size_t gate = QW_GATE_BYTES[pool];
    for (const Plane plane : {Plane::Gate, Plane::Up, Plane::Down}) {
        const int pi = static_cast<int>(plane);
        const bool down = plane == Plane::Down;
        const int in = down ? expert_hidden : moe_width;
        const int out = down ? moe_width : expert_hidden;
        const int type = down ? (pool == 2 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K) : types[pool];
        const size_t stride = (down ? QW_DOWN_BYTES[pool] : gate) / out;
        const size_t offset = plane == Plane::Gate ? 0 : plane == Plane::Up ? gate : 2 * gate;
        const block_q8_1* activation = down ? s->hit.indexed.codes[0] : s->route.unit[0];
        const float* scale = down ? s->hit.indexed.scale[0] : s->route.scale[0];
        float* actual = &s->hit.out[0][0];
        if (project(ctx, nullptr, s->route.columns, activation, scale, actual, pool, plane, 1) != QW_OK) return fenced_error();
        for (int rank = 0; rank < route_count; ++rank) {
            const auto* xq = down ? s->hit.indexed.codes[rank] : activation;
            const bool miss = ids[rank] < 0;
            const uint8_t* weights = ctx.pool[pool] + offset + size_t(miss ? 0 : ids[rank]) * qw_slot_bytes(pool);
            const int32_t* ref_id = miss ? &s->route.columns[0].slot[rank] : &s->route.columns[1].slot[0];
            const size_t bytes = out * sizeof(float);
            if (qw_mmvq_ids(type, weights, stride, xq, ref_id, s->output[0], in, out, 1, stream) != QW_OK ||
                cudaMemcpyAsync(result.interleaved[pi][rank], actual + rank * out, bytes,
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaMemcpyAsync(result.contiguous[pi][rank], s->output[0], bytes,
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) return fenced_error();
        }
    }
    return QW_OK;
}
