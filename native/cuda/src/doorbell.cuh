#pragma once

#include "engine.cuh"
#include <atomic>

struct RouteScratch;

struct JobClock {
    uint64_t published_ns, timeout_ns, cpu_seen_ns, cpu_seen_at_timeout_ns;
};

struct alignas(64) QvJob {
    volatile uint32_t job;
    uint32_t layer, n_miss, n_cols, ranked_misses, padding0;
    JobClock clock;
    uint32_t padding_clock[2];
    uint16_t expert[64];
    float weight[64][8];
    alignas(4) uint8_t x_q8k[8][2336];
    alignas(64) uint32_t done;
    volatile uint32_t status;
    uint32_t padding1[14];
    alignas(64) float y[8][2048];
    uint8_t miss_by_rank[8][8];
};

static_assert(sizeof(QvJob) == 86592 && alignof(QvJob) == 64);
static_assert(offsetof(QvJob, clock) == 24);
static_assert(offsetof(QvJob, x_q8k) == 2240);
static_assert(offsetof(QvJob, done) == 20928 && offsetof(QvJob, y) == 20992);
static_assert(offsetof(QvJob, miss_by_rank) == 86528);
static_assert(offsetof(QvJob, done) % std::atomic_ref<uint32_t>::required_alignment == 0);

inline bool qw_job_ready(qw_ctx& ctx) {
    if (!ctx.job_awaiting_done) return true;
    const auto done = std::atomic_ref<uint32_t>(ctx.job_host->done).load(std::memory_order_acquire);
    if (ctx.job_host->job != done) return false;
    ctx.job_awaiting_done = false;
    return true;
}

constexpr int prefill_job_experts = 256;
constexpr int prefill_job_rows = 2048;

struct alignas(64) QvPrefillJob {
    volatile uint32_t job;
    uint32_t layer, n_exp, n_rows;
    JobClock clock;
    uint32_t padding_clock[4];
    uint16_t expert[prefill_job_experts];
    uint32_t first[prefill_job_experts + 1];
    uint32_t sorted[prefill_job_rows];
    alignas(4) uint8_t x_q8k[prefill_job_rows][2336];
    alignas(64) volatile uint32_t done;
    volatile uint32_t status;
    uint32_t padding1[14];
    alignas(64) float y[prefill_job_rows][2048];
};

static_assert(sizeof(QvPrefillJob) == 21571264 && alignof(QvPrefillJob) == 64);
static_assert(offsetof(QvPrefillJob, clock) == 16);
static_assert(offsetof(QvPrefillJob, expert) == 64 && offsetof(QvPrefillJob, first) == 576);
static_assert(offsetof(QvPrefillJob, sorted) == 1604 && offsetof(QvPrefillJob, x_q8k) == 9796);
static_assert(offsetof(QvPrefillJob, done) == 4793984 && offsetof(QvPrefillJob, status) == 4793988);
static_assert(offsetof(QvPrefillJob, y) == 4794048);

struct PrefillJobSpec {
    uint32_t n_exp, n_rows;
    uint16_t expert[prefill_job_experts];
    uint32_t first[prefill_job_experts + 1];
    uint32_t source_first[prefill_job_experts];
};

bool qw_prefill_job_idle(const qw_ctx&);
int qw_launch_prefill_job(qw_ctx&, const PrefillJobSpec*, const int32_t* sorted_rows,
                           const float* mixed, int layer, int rows);
int qw_finish_prefill_job(qw_ctx&, float* down, int rows);
int qw_launch_miss_pack(qw_ctx&, const RouteScratch*, int layer, int k);
int qw_launch_ring(qw_ctx&);
int qw_launch_wait(qw_ctx&, uint64_t* elapsed_ns = nullptr);
int qw_prepare_primary(unsigned* effective_flags);
