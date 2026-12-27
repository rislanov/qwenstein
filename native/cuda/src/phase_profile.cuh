#pragma once

#include "engine.cuh"

#include <chrono>

enum Phase : int {
    EmbedPhase, PlePhase, HcPhase, GdnPhase, QsaPhase, RouterPhase, MoeGpuPhase,
    MoeWaitPhase, MergePhase, HeadPhase, HostGapPhase, PhaseCount,
};

struct QvProfile {
    using Clock = std::chrono::steady_clock;
    static constexpr int max_marks = 512;
    cudaEvent_t events[max_marks]{};
    Phase phases[max_marks]{};
    double totals[PhaseCount]{};
    Clock::time_point begin{};
    int next = 0;
    int tokens = 0;
    bool active = false;
    bool recording = false;

    ~QvProfile() {
        for (auto& event : events) {
            if (event) cudaEventDestroy(event);
        }
    }

    bool init() {
        for (auto& event : events) {
            if (cudaEventCreate(&event) != cudaSuccess) return false;
        }
        return true;
    }

    int mark(cudaStream_t stream, Phase phase) {
        if (next == max_marks || cudaEventRecord(events[next], stream) != cudaSuccess) return QW_ECUDA;
        phases[next++] = phase;
        return QW_OK;
    }

    int start(cudaStream_t stream) {
        next = 0;
        begin = Clock::now();
        return mark(stream, HostGapPhase);
    }

    int finish() {
        const double wall = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        double times[PhaseCount]{};
        double device = 0.0;
        for (int i = 1; i < next; ++i) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, events[i - 1], events[i]) != cudaSuccess) return QW_ECUDA;
            times[phases[i]] += ms;
            device += ms;
        }
        times[HostGapPhase] += wall > device ? wall - device : 0.0;
        for (int phase = 0; phase < PhaseCount; ++phase) totals[phase] += times[phase];
        ++tokens;
        return QW_OK;
    }
};

inline int qw_phase(qw_ctx& ctx, Phase phase, int status) {
    if (status != QW_OK || !ctx.profile || !ctx.profile->recording) return status;
    return ctx.profile->mark(ctx.compute, phase);
}
