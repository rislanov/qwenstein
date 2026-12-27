#include "doorbell.cuh"
#include "moe.cuh"
#include "moe_quant.cuh"

#include <cuda.h>
#include <cstring>

namespace {
constexpr uint64_t probe_wait_ns = 50'000'000;
constexpr uint64_t minimum_wait_ns = 200'000'000;
constexpr uint64_t step_p999_ns = 1'538'100;  // Larger of token and window p99.9 in K3.
constexpr uint64_t prefill_row_p999_ns = 222'151;

__host__ __device__ constexpr uint64_t phase_wait_ns(uint64_t p999) {
    return 4 * p999 > minimum_wait_ns ? 4 * p999 : minimum_wait_ns;
}
constexpr int pack_threads = 256;
constexpr int max_misses = route_count * moe_window;
constexpr int q8k_words = sizeof(QvJob::x_q8k[0]) / sizeof(uint32_t);

__device__ inline void publish(volatile uint32_t* word, uint32_t value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(word), "r"(value) : "memory");
}

__device__ inline uint32_t observe(const volatile uint32_t* word) {
    uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
    return value;
}

__device__ inline uint64_t gpu_clock_ns() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

__device__ inline void start_job_clock(JobClock& clock) {
    clock.cpu_seen_ns = 0;
    clock.timeout_ns = 0;
    clock.published_ns = gpu_clock_ns();
}

__device__ inline void record_job_timeout(JobClock& clock, uint64_t now) {
    uint64_t seen;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(&clock.cpu_seen_ns) : "memory");
    clock.cpu_seen_at_timeout_ns = seen;
    clock.timeout_ns = now;
}

__global__ void k_miss_pack(QvDev* dev, QvJob* job, const RouteScratch* route, int layer, int k,
                               int rank_mode) {
    if (dev->err != QW_OK) return;
    const bool ranked = rank_mode != 0;
    __shared__ uint16_t expert[max_misses];
    __shared__ int8_t ranks[max_misses][moe_window];
    __shared__ int count;
    if (threadIdx.x == 0) {
        int size = 0;
        for (int col = 0; col < k; ++col) {
            const auto& selected = route->columns[col];
            for (int rank = 0; rank < route_count; ++rank) {
                if (selected.slot[rank] >= 0 || selected.slot[rank] == baseline_mapped_slot ||
                    (rank_mode == 3 && route->columns[baseline_gpu_column].slot[rank] == baseline_mapped_slot)) {
                    if (ranked) job->miss_by_rank[col][rank] = UINT8_MAX;
                    continue;
                }
                const uint16_t id = selected.expert[rank];
                int miss = 0;
                while (miss < size && expert[miss] != id) ++miss;
                if (miss == size) {
                    expert[size++] = id;
                    for (int i = 0; i < k; ++i) ranks[miss][i] = -1;
                }
                ranks[miss][col] = static_cast<int8_t>(rank);
                if (ranked) job->miss_by_rank[col][rank] = static_cast<uint8_t>(miss);
            }
        }
        count = size;
        dev->n_miss_cur = size;
        dev->n_miss_token += size;
        if (size != 0) {
            uint32_t next = dev->job_counter + 1;
            dev->job_counter = next == 0 ? 1 : next;
            job->layer = layer;
            job->n_miss = size;
            job->n_cols = k;
            job->ranked_misses = rank_mode;
        }
    }
    __syncthreads();
    if (count == 0) return;
    for (int i = threadIdx.x; i < count; i += pack_threads) job->expert[i] = expert[i];
    for (int i = threadIdx.x; i < count * k; i += pack_threads) {
        const int col = i % k;
        const int miss = i / k;
        const int rank = ranks[miss][col];
        job->weight[miss][col] = rank < 0 ? 0.0f : route->columns[col].weight[rank];
    }
    const auto* input = reinterpret_cast<const uint32_t*>(&route->activation[0][0]);
    auto* target = reinterpret_cast<uint32_t*>(&job->x_q8k[0][0]);
    for (int i = threadIdx.x; i < k * q8k_words; i += pack_threads) target[i] = input[i];
    __threadfence_system();
}

__global__ void k_ring(const QvDev* dev, QvJob* job) {
    if (dev->err == QW_OK && dev->n_miss_cur != 0) {
        start_job_clock(job->clock);
        publish(&job->job, dev->job_counter);
    }
}

__device__ uint64_t wait_until(QvDev* dev, QvJob* job, uint32_t want, uint64_t start, uint64_t limit_ns) {
    while (observe(&job->done) != want) {
        const uint64_t now = gpu_clock_ns();
        const uint64_t elapsed = now - start;
        if (elapsed >= limit_ns) {
            record_job_timeout(job->clock, now);
            dev->err = QW_ETIMEOUT;
            return elapsed;
        }
        __nanosleep(256);
    }
    if (observe(&job->status) != 0) dev->err = QW_ECPU;
    return gpu_clock_ns() - start;
}

__global__ void k_wait(QvDev* dev, QvJob* job, uint64_t* elapsed_ns) {
    if (dev->err != QW_OK || dev->n_miss_cur == 0) return;
    const uint64_t elapsed = wait_until(dev, job, dev->job_counter, gpu_clock_ns(), phase_wait_ns(step_p999_ns));
    if (elapsed_ns) *elapsed_ns = elapsed;
}

__global__ void k_prefill_pack(QvDev* dev, QvPrefillJob* job, const PrefillJobSpec* spec,
                               const int32_t* sorted_rows, const float* mixed, int layer) {
    if (dev->err != QW_OK) return;
    const uint32_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    __shared__ uint32_t source;
    if (tid == 0) {
        uint32_t lo = 0, hi = spec->n_exp;
        while (lo + 1 < hi) {
            const uint32_t mid = (lo + hi) / 2;
            if (spec->first[mid] <= row) lo = mid;
            else hi = mid;
        }
        const uint32_t sorted = spec->source_first[lo] + row - spec->first[lo];
        job->sorted[row] = sorted;
        source = sorted_rows[sorted];
        if (row == 0) {
            job->layer = layer;
            job->n_exp = spec->n_exp;
            job->n_rows = spec->n_rows;
            job->first[spec->n_exp] = spec->n_rows;
        }
    }
    if (row == 0 && tid < spec->n_exp) {
        job->expert[tid] = spec->expert[tid];
        job->first[tid] = spec->first[tid];
    }
    __syncthreads();
    auto* output = reinterpret_cast<block_q8_K*>(job->x_q8k[row]);
    const auto* input = mixed + size_t(source) * moe_width;
    for (int i = 0; i < moe_width / QK_K; ++i) {
        const auto q = quantize_expert_block(input[i * QK_K + tid], dev);
        if (tid == 0) output[i].d = q.scale;
        output[i].qs[tid] = q.value;
        const int sum = __reduce_add_sync(lane < 16 ? 0x0000FFFFu : 0xFFFF0000u, static_cast<int>(q.value));
        if (tid % 16 == 0) output[i].bsums[tid / 16] = static_cast<int16_t>(sum);
        __syncthreads();
    }
    __threadfence_system();
}

__global__ void k_prefill_ring(QvDev* dev, QvPrefillJob* job, bool timing) {
    if (dev->err != QW_OK) return;
    const uint32_t next = dev->prefill_counter + 1;
    dev->prefill_counter = next == 0 ? 1 : next;
    start_job_clock(job->clock);
    if (timing) dev->prefill_started_ns = job->clock.published_ns;
    publish(&job->job, dev->prefill_counter);
}

__global__ void k_prefill_wait(QvDev* dev, QvPrefillJob* job, bool timing) {
    if (dev->err != QW_OK) return;
    const uint64_t start = gpu_clock_ns();
    const uint64_t limit_ns = phase_wait_ns(prefill_row_p999_ns * job->n_rows);
    while (observe(&job->done) != dev->prefill_counter) {
        const uint64_t now = gpu_clock_ns();
        if (now - start >= limit_ns) {
            record_job_timeout(job->clock, now);
            dev->err = QW_ETIMEOUT;
            break;
        }
        __nanosleep(256);
    }
    if (dev->err == QW_OK && observe(&job->status) != 0) dev->err = QW_ECPU;
    if (timing) {
        printf("prefill GPU layer=%u rows=%u gpu_overlap_ms=%.3f cpu_wait_ms=%.3f status=%u\n",
               job->layer, job->n_rows, double(start - dev->prefill_started_ns) * 1e-6,
               double(gpu_clock_ns() - start) * 1e-6, dev->err);
    }
}

__global__ void k_prefill_scatter(const QvDev* dev, const QvPrefillJob* job, float* down) {
    if (dev->err != QW_OK) return;
    const int row = blockIdx.x;
    auto* output = down + size_t(job->sorted[row]) * moe_width;
    for (int i = threadIdx.x; i < moe_width; i += blockDim.x) output[i] = __ldcv(&job->y[row][i]);
}

__device__ uint8_t probe_byte(uint32_t round, uint32_t index) {
    uint32_t value = (round + 1) * 0x9E3779B9u + index * 0x85EBCA77u;
    value ^= value >> 13;
    return static_cast<uint8_t>(value ^ (value >> 16));
}

__global__ void k_probe(QvDev* dev, QvJob* job, uint64_t* readings, int rounds) {
    __shared__ uint32_t sum;
    const int tid = threadIdx.x;
    for (int round = 0; round < rounds; ++round) {
        if (tid == 0) {
            sum = 0;
            job->layer = 4;
            job->n_miss = 1;
            job->n_cols = 1;
            job->expert[0] = 0;
            job->weight[0][0] = 1.0f;
        }
        __syncthreads();
        uint32_t partial = 0;
        for (int i = tid; i < sizeof(job->x_q8k[0]); i += pack_threads) {
            const uint8_t b = probe_byte(round, i);
            job->x_q8k[0][i] = b;
            partial += b;
        }
        __threadfence_system();
        partial = __reduce_add_sync(0xFFFFFFFFu, partial);
        if (tid % 32 == 0) atomicAdd(&sum, partial);
        __syncthreads();
        if (tid == 0) {
            uint32_t next = dev->job_counter + 1;
            dev->job_counter = next == 0 ? 1 : next;
            const uint64_t start = gpu_clock_ns();
            start_job_clock(job->clock);
            publish(&job->job, dev->job_counter);
            readings[round] = wait_until(dev, job, dev->job_counter, start, probe_wait_ns);
        }
        __syncthreads();
        if (dev->err != QW_OK) return;
        for (int i = tid; i < moe_width; i += pack_threads) {
            const float value = __ldcv(job->y[0] + i);
            if (value != static_cast<float>(sum + i)) atomicCAS(&dev->err, QW_OK, QW_EFAILED);
        }
        __syncthreads();
        if (dev->err != QW_OK) return;
    }
}

int launch_graph(qw_ctx& ctx, cudaGraphExec_t exec, cudaEvent_t done) {
    if (cudaGraphLaunch(exec, ctx.compute) != cudaSuccess) return QW_ECUDA;
    const auto query = cudaStreamQuery(ctx.compute);
    if (query != cudaSuccess && query != cudaErrorNotReady) return QW_ECUDA;
    if (cudaEventRecord(done, ctx.compute) != cudaSuccess ||
        cudaEventSynchronize(done) != cudaSuccess) return QW_ECUDA;
    return QW_OK;
}

int launch_status() { return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA; }
}

int qw_prepare_primary(unsigned* effective_flags) {
    CUcontext current{};
    CUdevice device{};
    unsigned flags = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS) return QW_ECUDA;
    if (current) {
        if (cuCtxGetFlags(&flags) != CUDA_SUCCESS) return QW_ECUDA;
    } else {
        int active = 0;
        if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxGetState(device, &flags, &active) != CUDA_SUCCESS) return QW_ECUDA;
        if (!active) {
            const unsigned spin = (flags & ~CU_CTX_SCHED_MASK) | CU_CTX_SCHED_SPIN;
            if (cuDevicePrimaryCtxSetFlags(device, spin) == CUDA_SUCCESS) {
                flags = spin;
            } else if (cuDevicePrimaryCtxGetState(device, &flags, &active) != CUDA_SUCCESS || !active) {
                return QW_ECUDA;
            }
        }
    }
    if (effective_flags) *effective_flags = flags;
    return QW_OK;
}

int qw_alloc_doorbells(void** out, size_t* bytes) {
    if (!out || !bytes) return QW_EINVAL;
    *out = nullptr;
    *bytes = 0;
    const auto status = cudaHostAlloc(out, sizeof(QvJob), cudaHostAllocMapped | cudaHostAllocPortable);
    if (status != cudaSuccess) return status == cudaErrorMemoryAllocation ? QW_ENOMEM : QW_ECUDA;
    std::memset(*out, 0, sizeof(QvJob));
    *bytes = sizeof(QvJob);
    return QW_OK;
}

void qw_free_doorbells(void* host) {
    if (host) cudaFreeHost(host);
}

int qw_alloc_prefill_job(void** out, size_t* bytes) {
    if (!out || !bytes) return QW_EINVAL;
    *out = nullptr;
    *bytes = 0;
    const auto status = cudaHostAlloc(out, sizeof(QvPrefillJob), cudaHostAllocMapped | cudaHostAllocPortable);
    if (status != cudaSuccess) return status == cudaErrorMemoryAllocation ? QW_ENOMEM : QW_ECUDA;
    std::memset(*out, 0, sizeof(QvPrefillJob));
    *bytes = sizeof(QvPrefillJob);
    return QW_OK;
}

bool qw_prefill_job_idle(const qw_ctx& ctx) {
    const auto* job = ctx.prefill_job_host;
    return !job || job->job == job->done;
}

int qw_set_prefill_job(qw_ctx* ctx, void* host, size_t bytes) {
    if (!ctx || ctx->failed || ctx->state_dirty ||
        (host && (bytes != sizeof(QvPrefillJob) || uintptr_t(host) % alignof(QvPrefillJob))) ||
        (!host && bytes != 0)) return QW_EINVAL;
    const auto compute = cudaStreamSynchronize(ctx->compute);
    const auto copy = cudaStreamSynchronize(ctx->copy);
    if (compute != cudaSuccess || copy != cudaSuccess) {
        ctx->failed = true;
        return QW_ECUDA;
    }
    if (!qw_prefill_job_idle(*ctx)) return QW_EINVAL;
    QvPrefillJob* device = nullptr;
    if (host && cudaHostGetDevicePointer(&device, host, 0) != cudaSuccess) return QW_ECUDA;
    auto* incoming = static_cast<QvPrefillJob*>(host);
    if (incoming && incoming != ctx->prefill_job_host &&
        (incoming->job != 0 || incoming->done != 0)) return QW_EINVAL;
    ctx->prefill_job = device;
    ctx->prefill_job_host = incoming;
    return QW_OK;
}

int qw_launch_prefill_job(qw_ctx& ctx, const PrefillJobSpec* spec, const int32_t* sorted_rows,
                           const float* mixed, int layer, int rows) {
    if (rows == 0) return QW_OK;
    if (!ctx.prefill_job || rows < 1 || rows > prefill_job_rows) return QW_EINVAL;
    k_prefill_pack<<<rows, QK_K, 0, ctx.compute>>>(ctx.dev, ctx.prefill_job, spec, sorted_rows, mixed, layer);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    const bool timing = (ctx.config.flags & QW_FLAG_PREFILL_CPU_TIME) != 0;
    k_prefill_ring<<<1, 1, 0, ctx.compute>>>(ctx.dev, ctx.prefill_job, timing);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_finish_prefill_job(qw_ctx& ctx, float* down, int rows) {
    if (rows == 0) return QW_OK;
    const bool timing = (ctx.config.flags & QW_FLAG_PREFILL_CPU_TIME) != 0;
    k_prefill_wait<<<1, 1, 0, ctx.compute>>>(ctx.dev, ctx.prefill_job, timing);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    k_prefill_scatter<<<rows, pack_threads, 0, ctx.compute>>>(ctx.dev, ctx.prefill_job, down);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_set_doorbells(qw_ctx* ctx, void* host, size_t bytes) {
    if (!ctx || ctx->failed || ctx->pending_window || (host && (bytes != sizeof(QvJob) || uintptr_t(host) % alignof(QvJob))) ||
        (!host && bytes != 0)) return QW_EINVAL;
    if (cudaStreamSynchronize(ctx->compute) != cudaSuccess ||
        cudaStreamSynchronize(ctx->copy) != cudaSuccess) return QW_ECUDA;
    if (!qw_job_ready(*ctx)) return QW_EINVAL;
    QvJob* device = nullptr;
    if (host && cudaHostGetDevicePointer(&device, host, 0) != cudaSuccess) return QW_ECUDA;
    if (device != ctx->job) {
        const int status = qw_release_graphs(*ctx);
        if (status != QW_OK) return status;
    }
    ctx->job = device;
    ctx->job_host = static_cast<QvJob*>(host);
    return QW_OK;
}

int qw_launch_miss_pack(qw_ctx& ctx, const RouteScratch* route, int layer, int k) {
    if (!ctx.job || k < 1 || k > moe_window || layer < 0 || layer >= QW_LAYERS) return QW_EINVAL;
    const int rank_mode = qw_baseline_expert_step(ctx, k) ? 3 : int(k > 1 && ctx.suffix_decode_math);
    k_miss_pack<<<1, pack_threads, 0, ctx.compute>>>(ctx.dev, ctx.job, route, layer, k, rank_mode);
    return launch_status();
}

int qw_launch_ring(qw_ctx& ctx) {
    if (!ctx.job) return QW_EINVAL;
    k_ring<<<1, 1, 0, ctx.compute>>>(ctx.dev, ctx.job);
    return launch_status();
}

int qw_launch_wait(qw_ctx& ctx, uint64_t* elapsed_ns) {
    if (!ctx.job) return QW_EINVAL;
    k_wait<<<1, 1, 0, ctx.compute>>>(ctx.dev, ctx.job, elapsed_ns);
    return launch_status();
}

int qw_doorbell_probe(qw_ctx* ctx, int rounds, uint64_t* readings) {
    if (!ctx || !ctx->job || ctx->failed || ctx->pending_window || !qw_job_ready(*ctx) ||
        !readings || rounds < 1 || rounds > 10'000 ||
        ctx->budget.scratch_bytes < static_cast<size_t>(rounds) * sizeof(uint64_t)) return QW_EINVAL;
    const auto stream = ctx->compute;
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t done{};
    const auto release = [&](int status) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) status = QW_ECUDA;
        if (done) cudaEventDestroy(done);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        return status;
    };
    auto* device = reinterpret_cast<uint64_t*>(ctx->scratch);
    const size_t bytes = rounds * sizeof(uint64_t);
    if (cudaMemsetAsync(device, 0, bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(&ctx->dev->err, 0, sizeof(ctx->dev->err), stream) != cudaSuccess ||
        cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return release(QW_ECUDA);
    k_probe<<<1, pack_threads, 0, stream>>>(ctx->dev, ctx->job, device, rounds);
    const int kernel = launch_status();
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || kernel != QW_OK ||
        cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess ||
        launch_graph(*ctx, exec, done) != QW_OK) return release(QW_ECUDA);
    uint32_t status = 0;
    if (cudaMemcpyAsync(readings, device, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(&status, &ctx->dev->err, sizeof(status), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return release(QW_ECUDA);
    return release(static_cast<int>(status));
}
