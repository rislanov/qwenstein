#pragma once

#include "qw.h"
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

// GPU events bracket a warmed captured chain to amortize host submission.
template<class Launch>
int qw_time_graph(cudaStream_t stream, Launch launch, float& elapsed_us, int warmup_ms = 0) {
    struct Resources {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        cudaEvent_t begin{}, end{};
        ~Resources() {
            if (end) cudaEventDestroy(end);
            if (begin) cudaEventDestroy(begin);
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
        }
    } r;
    constexpr int repeats = 64;
    if (cudaEventCreate(&r.begin) != cudaSuccess ||
        cudaEventCreate(&r.end) != cudaSuccess ||
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return QW_ECUDA;
    int status = QW_OK;
    for (int i = 0; i < repeats && status == QW_OK; ++i) status = launch();
    if (cudaStreamEndCapture(stream, &r.graph) != cudaSuccess || status != QW_OK ||
        cudaGraphInstantiate(&r.exec, r.graph, 0) != cudaSuccess) return QW_ECUDA;
    const auto warmup = std::chrono::steady_clock::now() + std::chrono::milliseconds(warmup_ms);
    do {
        for (int warm = 0; warm < 32; ++warm) {
            if (cudaGraphLaunch(r.exec, stream) != cudaSuccess) {
                cudaStreamSynchronize(stream);
                return QW_ECUDA;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
    } while (std::chrono::steady_clock::now() < warmup);
    float samples[7];
    for (float& sample : samples) {
        if (cudaEventRecord(r.begin, stream) != cudaSuccess ||
            cudaGraphLaunch(r.exec, stream) != cudaSuccess ||
            cudaEventRecord(r.end, stream) != cudaSuccess ||
            cudaEventSynchronize(r.end) != cudaSuccess ||
            cudaEventElapsedTime(&sample, r.begin, r.end) != cudaSuccess) {
            cudaStreamSynchronize(stream);
            return QW_ECUDA;
        }
    }
    std::sort(std::begin(samples), std::end(samples));
    elapsed_us = 1000.0f / repeats * samples[3];
    return QW_OK;
}
