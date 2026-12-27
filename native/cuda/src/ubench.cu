#include "qw.h"
#include "mmvq.h"

#include <cuda.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <immintrin.h>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int short_repeats = 96;
constexpr int doorbell_repeats = 10'000;

struct Samples {
    double median_us;
    double p99_us;
    double max_us;
};

template<size_t N>
Samples summary(std::array<double, N>& samples) {
    std::sort(samples.begin(), samples.end());
    return {(samples[(N - 1) / 2] + samples[N / 2]) * 0.5,
            samples[(N * 99 + 99) / 100 - 1], samples.back()};
}

template<class F>
int host_samples(Samples& out, F operation) {
    std::array<double, short_repeats> samples;
    for (auto& elapsed : samples) {
        const auto start = Clock::now();
        if (!operation()) return QW_ECUDA;
        elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    out = summary(samples);
    return QW_OK;
}

struct DriverContext {
    CUcontext handle{};
    bool open(unsigned flags) {
        CUdevice device;
        return cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
               cuCtxCreate(&handle, nullptr, flags, device) == CUDA_SUCCESS;
    }
    ~DriverContext() { if (handle) cuCtxDestroy(handle); }
};

struct Stream {
    cudaStream_t handle{};
    bool open() { return cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking) == cudaSuccess; }
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
};

struct Event {
    cudaEvent_t handle{};
    bool open(unsigned flags) { return cudaEventCreateWithFlags(&handle, flags) == cudaSuccess; }
    ~Event() { if (handle) cudaEventDestroy(handle); }
};

struct Buffer {
    void* ptr{};
    bool open(size_t bytes) { return cudaMalloc(&ptr, bytes) == cudaSuccess; }
    ~Buffer() { if (ptr) cudaFree(ptr); }
};

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};

__global__ void empty_kernel() {}

int event_probe(unsigned schedule, unsigned event_flags, Samples& out) {
    DriverContext context;
    Stream stream;
    Event event;
    if (!context.open(schedule) || !stream.open() || !event.open(event_flags)) return QW_ECUDA;
    return host_samples(out, [&] {
        empty_kernel<<<1, 1, 0, stream.handle>>>();
        return cudaGetLastError() == cudaSuccess && cudaEventRecord(event.handle, stream.handle) == cudaSuccess &&
               cudaEventSynchronize(event.handle) == cudaSuccess;
    });
}

int graph_probe(int nodes, cudaStream_t stream, Samples& out) {
    Graph graph;
    if (cudaGraphCreate(&graph.graph, 0) != cudaSuccess) return QW_ECUDA;
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(empty_kernel);
    params.gridDim = dim3(1);
    params.blockDim = dim3(1);
    cudaGraphNode_t prior{};
    for (int i = 0; i < nodes; ++i) {
        cudaGraphNode_t node;
        if (cudaGraphAddKernelNode(&node, graph.graph, prior ? &prior : nullptr, prior ? 1 : 0, &params) != cudaSuccess) {
            return QW_ECUDA;
        }
        prior = node;
    }
    if (cudaGraphInstantiate(&graph.exec, graph.graph, 0) != cudaSuccess ||
        cudaGraphLaunch(graph.exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
    std::array<double, short_repeats> samples;
    for (auto& elapsed : samples) {
        const auto start = Clock::now();
        if (cudaGraphLaunch(graph.exec, stream) != cudaSuccess) return QW_ECUDA;
        elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
    }
    out = summary(samples);
    return QW_OK;
}

void CUDART_CB host_increment(void* data) { ++*static_cast<uint32_t*>(data); }

struct alignas(64) Bells {
    alignas(64) uint32_t ready;
    alignas(64) uint32_t reply;
    alignas(64) uint32_t done;
};

struct MappedBells {
    Bells* host{};
    Bells* device{};
    bool open() {
        if (cudaHostAlloc(&host, sizeof(Bells), cudaHostAllocMapped) != cudaSuccess) return false;
        std::construct_at(host);
        return cudaHostGetDevicePointer(&device, host, 0) == cudaSuccess;
    }
    ~MappedBells() { if (host) cudaFreeHost(host); }
};

__device__ void publish(uint32_t* word, uint32_t value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(word), "r"(value) : "memory");
}

__device__ uint32_t acquire(const uint32_t* word) {
    uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
    return value;
}

__device__ uint64_t gpu_clock_ns() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

__global__ void spin_exchange(Bells* bells, uint32_t generation) {
    publish(&bells->ready, generation);
    const auto start = gpu_clock_ns();
    while (acquire(&bells->reply) != generation) {
        if (gpu_clock_ns() - start > 200'000'000) {
            publish(&bells->done, UINT32_MAX);
            return;
        }
        __nanosleep(64);
    }
    publish(&bells->done, generation);
}

void CUDART_CB callback_exchange(void* payload) {
    auto* bells = static_cast<Bells*>(payload);
    const uint32_t generation = ++bells->ready;
    std::atomic_ref(bells->done).store(generation, std::memory_order_release);
}

int poll(uint32_t& word, uint32_t want, cudaStream_t stream, Clock::time_point deadline) {
    std::atomic_ref state(word);
    for (uint32_t i = 0;; ++i) {
        const uint32_t value = state.load(std::memory_order_acquire);
        if (value == want) return QW_OK;
        if (value == UINT32_MAX || Clock::now() >= deadline) return QW_ETIMEOUT;
        if ((i & 255) == 0) {
            const auto result = cudaStreamQuery(stream);
            if (result != cudaSuccess && result != cudaErrorNotReady) return QW_ECUDA;
        }
        _mm_pause();
    }
}

int exchange(int mode, Samples& out) {
    MappedBells bells;
    Stream stream;
    if (!stream.open() || !bells.open()) return QW_ECUDA;
    const auto driver_stream = reinterpret_cast<CUstream>(stream.handle);
    const CUdeviceptr ready = reinterpret_cast<CUdeviceptr>(&bells.device->ready);
    const CUdeviceptr reply = reinterpret_cast<CUdeviceptr>(&bells.device->reply);
    const CUdeviceptr done = reinterpret_cast<CUdeviceptr>(&bells.device->done);
    std::array<double, doorbell_repeats> samples;
    for (uint32_t generation = 1; generation <= samples.size(); ++generation) {
        const auto start = Clock::now();
        const auto deadline = start + std::chrono::milliseconds(250);
        if (mode == 0) {
            spin_exchange<<<1, 1, 0, stream.handle>>>(bells.device, generation);
            if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
        } else if (mode == 1) {
            if (cudaLaunchHostFunc(stream.handle, callback_exchange, bells.host) != cudaSuccess) return QW_ECUDA;
        } else {
            const auto write = cuStreamWriteValue32(driver_stream, ready, generation, CU_STREAM_WRITE_VALUE_DEFAULT);
            if (write == CUDA_ERROR_NOT_SUPPORTED) return QW_ENOTIMPL;
            if (write != CUDA_SUCCESS) return QW_ECUDA;
            const auto wait = cuStreamWaitValue32(driver_stream, reply, generation, CU_STREAM_WAIT_VALUE_EQ);
            if (wait == CUDA_ERROR_NOT_SUPPORTED) return QW_ENOTIMPL;
            if (wait != CUDA_SUCCESS) return QW_ECUDA;
            if (cuStreamWriteValue32(driver_stream, done, generation, CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS) {
                std::atomic_ref(bells.host->reply).store(generation, std::memory_order_release);
                cudaStreamSynchronize(stream.handle);
                return QW_ECUDA;
            }
        }
        int result = QW_OK;
        if (mode != 1) {
            result = poll(bells.host->ready, generation, stream.handle, deadline);
            // Also release a pending device wait when host publication times out.
            std::atomic_ref(bells.host->reply).store(generation, std::memory_order_release);
        }
        if (result == QW_OK) result = poll(bells.host->done, generation, stream.handle, deadline);
        if (result != QW_OK) {
            cudaStreamSynchronize(stream.handle);
            return result;
        }
        samples[generation - 1] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    if (cudaStreamSynchronize(stream.handle) != cudaSuccess) return QW_ECUDA;
    out = summary(samples);
    return QW_OK;
}
}

extern "C" QW_API int qw_ubench_sync(int operation, Samples* out) {
    if (!out || operation < 0 || operation > 6) return QW_EINVAL;
    if (operation == 1) return event_probe(CU_CTX_SCHED_SPIN, cudaEventDefault, *out);
    if (operation == 2) return event_probe(CU_CTX_SCHED_BLOCKING_SYNC, cudaEventBlockingSync, *out);
    Stream stream;
    if (!stream.open()) return QW_ECUDA;
    if (operation == 0) return host_samples(*out, [&] { return cudaStreamSynchronize(stream.handle) == cudaSuccess; });
    if (operation <= 5) return graph_probe(std::array{1, 50, 500}[operation - 3], stream.handle, *out);
    uint32_t counter = 0;
    const int status = host_samples(*out, [&] {
        return cudaLaunchHostFunc(stream.handle, host_increment, &counter) == cudaSuccess &&
               cudaStreamSynchronize(stream.handle) == cudaSuccess;
    });
    return status == QW_OK && counter != short_repeats ? QW_EFAILED : status;
}

extern "C" QW_API int qw_ubench_doorbell(int operation, Samples* out) {
    if (!out || operation < 0 || operation > 2) return QW_EINVAL;
    return exchange(operation, *out);
}

extern "C" QW_API int qw_ubench_arena_h2d(const void* host, size_t size, double* gb_s) {
    constexpr size_t bytes = 512ULL << 20;
    if (!host || size < bytes || !gb_s) return QW_EINVAL;
    Buffer device;
    Stream stream;
    Event begin, end;
    if (!device.open(bytes)) return QW_ENOMEM;
    if (!stream.open() || !begin.open(cudaEventDefault) || !end.open(cudaEventDefault)) return QW_ECUDA;
    const auto copy = [&] {
        return cudaMemcpyAsync(device.ptr, host, bytes, cudaMemcpyHostToDevice, stream.handle) == cudaSuccess;
    };
    if (!copy() || !copy() || cudaStreamSynchronize(stream.handle) != cudaSuccess) {
        cudaStreamSynchronize(stream.handle);
        return QW_ECUDA;
    }
    for (int i = 0; i < 3; ++i) {
        float ms = 0;
        if (cudaEventRecord(begin.handle, stream.handle) != cudaSuccess || !copy() ||
            cudaEventRecord(end.handle, stream.handle) != cudaSuccess || cudaEventSynchronize(end.handle) != cudaSuccess ||
            cudaEventElapsedTime(&ms, begin.handle, end.handle) != cudaSuccess || ms <= 0) {
            cudaStreamSynchronize(stream.handle);
            return QW_ECUDA;
        }
        gb_s[i] = bytes / (ms * 1e6);
    }
    return QW_OK;
}

extern "C" QW_API int qw_ubench_mmvq(int type, const void* weights, size_t bytes,
                                   int64_t row_stride, int k, int m, int columns,
                                   int width, Samples* out) {
    if (!out || !weights || k <= 0 || k % 32 != 0 || m <= 0 || row_stride <= 0 ||
        bytes != static_cast<size_t>(m) * row_stride || columns < 1 || columns > 8 ||
        (width != 1 && width != 8)) return QW_EINVAL;
    Stream stream;
    Buffer w, x, xq, y;
    Event start, end;
    const size_t x_stride = static_cast<size_t>(k) * sizeof(float);
    const size_t q_stride = static_cast<size_t>(k) / 32 * 36;
    if (!stream.open() || !w.open(bytes) || !x.open(x_stride * 8) || !xq.open(q_stride * 8) ||
        !y.open(static_cast<size_t>(m) * 8 * sizeof(float)) || !start.open(cudaEventDefault) ||
        !end.open(cudaEventDefault)) return QW_ECUDA;
    // A bit pattern for a normal finite float. Padding columns remain all zero.
    if (cudaMemsetAsync(x.ptr, 0, x_stride * 8, stream.handle) != cudaSuccess ||
        cudaMemsetAsync(x.ptr, 0x3d, x_stride * columns, stream.handle) != cudaSuccess ||
        cudaMemcpyAsync(w.ptr, weights, bytes, cudaMemcpyHostToDevice, stream.handle) != cudaSuccess ||
        qw_quantize_q8_1(static_cast<const float*>(x.ptr), xq.ptr, k, 8, stream.handle) != QW_OK) return QW_ECUDA;
    const auto project = [&] {
        if (width == 8) {
            return qw_mmvq(type, w.ptr, row_stride, xq.ptr, static_cast<float*>(y.ptr),
                            k, m, 8, stream.handle) == QW_OK;
        }
        for (int c = 0; c < columns; ++c) {
            const auto* input = static_cast<const uint8_t*>(xq.ptr) + c * q_stride;
            auto* result = static_cast<float*>(y.ptr) + static_cast<size_t>(c) * m;
            if (qw_mmvq(type, w.ptr, row_stride, input, result, k, m, 1, stream.handle) != QW_OK) return false;
        }
        return true;
    };
    for (int i = 0; i < 4; ++i) if (!project()) return QW_ECUDA;
    if (cudaStreamSynchronize(stream.handle) != cudaSuccess) return QW_ECUDA;
    constexpr int launches = 12;
    std::array<double, 9> samples;
    for (auto& elapsed : samples) {
        if (cudaEventRecord(start.handle, stream.handle) != cudaSuccess) return QW_ECUDA;
        for (int i = 0; i < launches; ++i) if (!project()) return QW_ECUDA;
        if (cudaEventRecord(end.handle, stream.handle) != cudaSuccess ||
            cudaEventSynchronize(end.handle) != cudaSuccess) return QW_ECUDA;
        float ms;
        if (cudaEventElapsedTime(&ms, start.handle, end.handle) != cudaSuccess || ms <= 0) return QW_ECUDA;
        elapsed = ms * (1000.0 / launches);
    }
    *out = summary(samples);
    return QW_OK;
}
