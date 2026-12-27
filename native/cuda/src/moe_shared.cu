#include "moe.cuh"
#include "doorbell.cuh"
#include "mmq.h"
#include "mmvq.h"
#include "phase_profile.cuh"

namespace {
constexpr int threads = 128;
constexpr size_t q8_stride(int n) { return n / QK8_0 * sizeof(block_q8_0); }

__global__ void k_shared_activate(SharedScratch* s, int k) {
    const int col = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float gate = s->gate[col][i];
    s->up[col][i] *= gate * (1.0f / (1.0f + expf(-gate)));
    if (i == 0 && col < k) s->scale[col] = 1.0f / (1.0f + expf(-s->scale[col]));
}

__global__ void k_shared_activate_batch(const float* gate, float* up, float* scale) {
    const int col = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = col * expert_hidden + i;
    const float g = gate[index];
    up[index] *= g * (1.0f / (1.0f + expf(-g)));
    if (i == 0) scale[col] = 1.0f / (1.0f + expf(-scale[col]));
}

__global__ void k_merge(const RouteScratch* routes, const SharedScratch* shared, const float* hit,
                        const float* cpu, float* output, QvDev* dev) {
    if (dev->err != QW_OK) return;
    const int col = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int off = col * moe_width + i;
    float value = hit[off];
    if (routes->columns[col].n_miss != 0) {
        if (cpu) value += __ldcv(cpu + off);
        else {
            if (i == 0) atomicCAS(&dev->err, QW_OK, QW_EFAILED);
            return;
        }
    }
    output[off] = __fadd_rn(value, __fmul_rn(shared->scale[col], shared->out[col][i]));
}

__global__ void k_filter_baseline_window(RouteScratch* routes, const uint8_t* resident, int cols,
                                         unsigned long long* mapped_hits, QvDev* dev) {
    const int col = threadIdx.x;
    if (col >= cols || dev->err != QW_OK) return;
    auto& selected = routes->columns[col];
    uint32_t misses = 0;
    uint32_t mapped = 0;
    for (int rank = 0; rank < route_count; ++rank) {
        const auto expert = selected.expert[rank];
        if (!resident[expert]) {
            selected.slot[rank] = -1;
            selected.missed[misses++] = expert;
        } else if (selected.slot[rank] < 0) {
            if (mapped_hits) {
                selected.slot[rank] = baseline_mapped_slot;
                ++mapped;
            } else {
                atomicCAS(&dev->err, QW_OK, QW_EFAILED);
            }
        }
    }
    selected.n_miss = misses;
    for (uint32_t index = misses; index < route_count; ++index) selected.missed[index] = 0;
    if (mapped) atomicAdd(mapped_hits, static_cast<unsigned long long>(mapped));
}

__global__ void k_split_baseline(RouteScratch* routes, const uint8_t* resident,
                                 unsigned long long* mapped_hits, QvDev* dev) {
    auto& gpu = routes->columns[baseline_gpu_column];
    auto& cpu = routes->columns[baseline_cpu_column];
    const auto& current = routes->columns[0];
    if (dev->err == QW_OK) {
        for (int rank = 0; rank < route_count; ++rank) {
            if (!mapped_hits && resident[current.expert[rank]] && current.slot[rank] < 0) {
                dev->err = QW_EFAILED;
                break;
            }
        }
    }
    if (dev->err != QW_OK) {
        gpu = {};
        cpu = {};
        for (int rank = 0; rank < route_count; ++rank) {
            gpu.slot[rank] = -1;
            cpu.slot[rank] = -1;
        }
        return;
    }
    gpu = current;
    cpu = current;
    unsigned mapped = 0;
    for (int rank = 0; rank < route_count; ++rank) {
        if (!resident[current.expert[rank]]) {
            gpu.slot[rank] = -1;
        } else {
            cpu.slot[rank] = -1;
            if (current.slot[rank] < 0) {
                gpu.slot[rank] = baseline_mapped_slot;
                ++mapped;
            }
        }
    }
    if (mapped) *mapped_hits += mapped;
}

__global__ void k_seed_split_error(RouteScratch* routes, QvDev* dev, uint32_t error) {
    for (int rank = 0; rank < route_count; ++rank) {
        routes->columns[baseline_gpu_column].slot[rank] = 17;
        routes->columns[baseline_cpu_column].slot[rank] = 23;
    }
    dev->err = error;
}

__global__ void k_merge_baseline(const RouteScratch* routes, const SharedScratch* shared,
                                 const HitScratch* hits, const QvJob* job, float* output, QvDev* dev) {
    if (dev->err != QW_OK) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto& current = routes->columns[0];
    const auto& gpu = routes->columns[baseline_gpu_column];
    float gpu_sum = 0.0f;
    float cpu_sum = 0.0f;
    bool has_cpu = false;
    for (int rank = 0; rank < route_count; ++rank) {
        const bool gpu_reference = gpu.slot[rank] != -1;
        const float gpu_value = gpu_reference ? hits->out[rank][i] : 0.0f;
        gpu_sum = __fadd_rn(gpu_sum, __fmul_rn(gpu_value, current.weight[rank]));
        if (gpu_reference) continue;
        has_cpu = true;
        const float weight = current.weight[rank];
        if (weight == 0.0f) continue;
        float value;
        if (current.slot[rank] >= 0) {
            value = hits->out[rank][i];
        } else {
            const uint8_t miss = job->miss_by_rank[0][rank];
            if (miss >= current.n_miss || miss >= route_count) {
                if (i == 0) atomicCAS(&dev->err, QW_OK, QW_ECPU);
                return;
            }
            value = __ldcv(&job->y[miss][i]);
        }
        cpu_sum = __fadd_rn(cpu_sum, __fmul_rn(weight, value));
    }
    float value = gpu_sum;
    if (has_cpu) value = __fadd_rn(value, cpu_sum);
    output[i] = __fadd_rn(value, __fmul_rn(shared->scale[0], shared->out[0][i]));
}

}

int qw_baseline_split_probe(qw_ctx* ctx) {
    if (!ctx || !ctx->baseline_resident_device || ctx->failed || ctx->host_position || ctx->state_dirty)
        return QW_EINVAL;
    RouteScratch* route = nullptr;
    const auto allocated = cudaMalloc(&route, sizeof(*route));
    if (allocated != cudaSuccess) return qw_cuda_status(allocated);
    int status = QW_OK;
    for (const uint32_t error : {QW_ETIMEOUT, QW_ENONFINITE}) {
        qw_route_observation selected[2];
        k_seed_split_error<<<1, 1, 0, ctx->compute>>>(route, ctx->dev, error);
        k_split_baseline<<<1, 1, 0, ctx->compute>>>(route, ctx->baseline_resident_device, ctx->baseline_mapped_hits, ctx->dev);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(selected, &route->columns[baseline_gpu_column], sizeof(selected),
                            cudaMemcpyDeviceToHost, ctx->compute) != cudaSuccess ||
            cudaMemsetAsync(&ctx->dev->err, 0, sizeof(ctx->dev->err), ctx->compute) != cudaSuccess ||
            cudaStreamSynchronize(ctx->compute) != cudaSuccess) {
            status = QW_ECUDA;
            break;
        }
        for (const auto& observation : selected) {
            for (int slot : observation.slot) if (slot != -1) status = QW_EFAILED;
        }
    }
    if (cudaFree(route) != cudaSuccess && status == QW_OK) status = QW_ECUDA;
    return status;
}

static int launch_shared_step(const void* const* w, SharedScratch* s, const float* mixed,
                              const block_q8_1* packed, int k, cudaStream_t stream,
                              bool scalar_columns = false) {
    const int ncols = k == 1 || scalar_columns ? k : moe_window;
    int status = qw_gemv_f32(static_cast<const float*>(w[0]), mixed, s->scale, moe_width, 1, k, stream);
    if (status != QW_OK) return status;
    status = qw_mmvq_q8(w[1], q8_stride(moe_width), packed,
        &s->gate[0][0], moe_width, expert_hidden, ncols, stream, scalar_columns);
    if (status != QW_OK) return status;
    status = qw_mmvq_q8(w[2], q8_stride(moe_width), packed,
        &s->up[0][0], moe_width, expert_hidden, ncols, stream, scalar_columns);
    if (status != QW_OK) return status;
    k_shared_activate<<<dim3(expert_hidden / threads, ncols), threads, 0, stream>>>(s, k);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    status = qw_quantize_q8_1(&s->up[0][0], s->activation, expert_hidden, ncols, stream);
    if (status != QW_OK) return status;
    return qw_mmvq_q8(w[3], q8_stride(expert_hidden),
        s->activation, &s->out[0][0], expert_hidden, moe_width, ncols, stream, scalar_columns);
}

int qw_launch_shared(qw_ctx& ctx, SharedScratch* s, const float* mixed, const block_q8_1* packed,
                      int layer, int k) {
    if (layer < 0 || layer >= QW_LAYERS || k < 1 || k > moe_window) return QW_EINVAL;
    const auto& dense = ctx.dense[layer + 1];
    const void* w[] = {dense[SharedRouter], dense[SharedGate], dense[SharedUp], dense[SharedDown]};
    return launch_shared_step(w, s, mixed, packed, k, ctx.compute, ctx.suffix_decode_math);
}

extern "C" QW_API int qw_shared_step_probe(const void* const* weights, const float* mixed, int rows, void* packed,
                                             float* gate, float* up, float* down, float* scale, cudaStream_t stream) {
    if (rows < 64 || rows > 4096 || !weights || !mixed || !packed || !gate || !up || !down || !scale ||
        qw_mmq_packed_bytes(moe_width, rows) < sizeof(SharedScratch) + moe_width / QK8_1 * sizeof(block_q8_1))
        return QW_EINVAL;
    auto* s = static_cast<SharedScratch*>(packed);
    auto* xq = reinterpret_cast<block_q8_1*>(s + 1);
    const auto copy = [stream](float* dst, const float* src, size_t n) {
        return cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    };
    for (int col = 0; col < rows; ++col) {
        const auto* x = mixed + size_t(col) * moe_width;
        int status = qw_quantize_q8_1(x, xq, moe_width, 1, stream);
        if (status == QW_OK) status = launch_shared_step(weights, s, x, xq, 1, stream);
        if (status != QW_OK) return status;
        if (!copy(gate + size_t(col) * expert_hidden, s->gate[0], expert_hidden) ||
            !copy(up + size_t(col) * expert_hidden, s->up[0], expert_hidden) ||
            !copy(down + size_t(col) * moe_width, s->out[0], moe_width) || !copy(scale + col, s->scale, 1))
            return QW_ECUDA;
    }
    return QW_OK;
}

int qw_shared_batch(const void* const* weights, const float* mixed, int rows, void* packed,
                     float* gate, float* up, float* down, float* scale, cudaStream_t stream) {
    if (!weights || !packed || !gate || !up || !down || rows < 1 || rows > 4096) return QW_EINVAL;
    int status = qw_gemv_f32(static_cast<const float*>(weights[0]), mixed, scale, moe_width, 1, rows, stream);
    if (status == QW_OK) status = qw_mmq_pack_decode_q8(mixed, packed, moe_width, rows, stream);
    if (status == QW_OK) {
        status = qw_mmq(GGML_TYPE_Q8_0, weights[1], packed, gate, expert_hidden, rows, moe_width, stream);
    }
    if (status == QW_OK) {
        status = qw_mmq(GGML_TYPE_Q8_0, weights[2], packed, up, expert_hidden, rows, moe_width, stream);
    }
    if (status != QW_OK) return status;
    k_shared_activate_batch<<<dim3(expert_hidden / threads, rows), threads, 0, stream>>>(gate, up, scale);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    status = qw_mmq_pack_decode_q8(up, packed, expert_hidden, rows, stream);
    if (status != QW_OK) return status;
    return qw_mmq(GGML_TYPE_Q8_0, weights[3], packed, down, moe_width, rows, expert_hidden, stream);
}

int qw_launch_merge(qw_ctx& ctx, const RouteScratch* routes, const SharedScratch* shared,
                     const float* hit, const float* cpu, float* output, int k) {
    if (k < 1 || k > moe_window || !hit || !output) return QW_EINVAL;
    k_merge<<<dim3(moe_width / threads, k), threads, 0, ctx.compute>>>(
        routes, shared, hit, cpu, output, ctx.dev);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_launch_moe(qw_ctx& ctx, MoeScratch* s, const float* mixed, int layer, int k, uint64_t* wait_ns) {
    if (!ctx.job) return QW_EINVAL;
    const bool baseline = qw_baseline_expert_step(ctx, k);
    int status = qw_launch_route(ctx, &s->route, mixed, layer, k);
    if (status == QW_OK) status = qw_launch_route_pack(ctx, &s->route, mixed, k);
    if (status == QW_OK && ctx.baseline_resident_device && k > 1) {
        k_filter_baseline_window<<<1, moe_window, 0, ctx.compute>>>(
            &s->route, ctx.baseline_resident_device + layer * QW_EXPERTS, k, ctx.baseline_mapped_hits, ctx.dev);
        if (cudaGetLastError() != cudaSuccess) status = QW_ECUDA;
    }
    if (status == QW_OK && baseline) {
        k_split_baseline<<<1, 1, 0, ctx.compute>>>(
            &s->route, ctx.baseline_resident_device + layer * QW_EXPERTS, ctx.baseline_mapped_hits, ctx.dev);
        if (cudaGetLastError() != cudaSuccess) status = QW_ECUDA;
    }
    if (status == QW_OK) status = qw_launch_miss_pack(ctx, &s->route, layer, k);
    if (status == QW_OK) status = qw_launch_ring(ctx);
    const int cols = k == 1 ? 1 : moe_window;
    if (status == QW_OK) status = qw_quantize_q8_1(mixed, s->input_q, moe_width, k, ctx.compute);
    if (status == QW_OK && cols > k &&
        cudaMemsetAsync(s->input_q[k], 0, (cols - k) * sizeof(s->input_q[0]), ctx.compute) != cudaSuccess) {
        status = QW_ECUDA;
    }
    if (status == QW_OK) status = qw_launch_shared(ctx, &s->shared, mixed, s->input_q[0], layer, k);
    status = qw_phase(ctx, RouterPhase, status);
    if (status == QW_OK && baseline) {
        status = qw_launch_baseline_hits(ctx, &s->hit, &s->route, layer);
    } else if (status == QW_OK) {
        status = qw_launch_hits(ctx, &s->hit, &s->route, layer, k);
    }
    status = qw_phase(ctx, MoeGpuPhase, status);
    if (status == QW_OK) status = qw_launch_wait(ctx, wait_ns);
    status = qw_phase(ctx, MoeWaitPhase, status);
    if (status == QW_OK && baseline) {
        k_merge_baseline<<<moe_width / threads, threads, 0, ctx.compute>>>(
            &s->route, &s->shared, &s->hit, ctx.job, s->output[0], ctx.dev);
        return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
    }
    if (status == QW_OK) status = qw_launch_merge(
        ctx, &s->route, &s->shared, s->hit.weighted[0], ctx.job->y[0], s->output[0], k);
    return status;
}
