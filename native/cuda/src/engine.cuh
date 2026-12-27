#pragma once

#include "qw.h"
#include <cuda_runtime_api.h>

constexpr int QW_LAYERS = 40;
constexpr int QW_EXPERTS = 256;
constexpr int QW_ROUTED = 8;
constexpr int QW_MAX_WINDOW = 8;
constexpr uint64_t QW_MIN_FREE_BYTES = 700ULL * 1024 * 1024;
// cudaMemGetInfo is limited to setup (qw_info, qw_open_budgeted/initialize,
// allocate_arena, qw_prefill_prepare, qw_qsa_batch_prepare/load, qw_slot_table_publish)
// and the explicit budget receipt API (qw_stats).
inline int qw_cuda_status(cudaError_t status) {
    if (status == cudaSuccess) return QW_OK;
    if (status != cudaErrorMemoryAllocation) return QW_ECUDA;
    // A handled allocation error must not be reported again by the recovery kernel.
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) cudaGetLastError();
    return QW_ENOMEM;
}

inline int qw_sync_status(cudaStream_t stream, int status) {
    const int fence = qw_cuda_status(cudaStreamSynchronize(stream));
    if (fence == QW_ECUDA ||
        (fence == QW_ENOMEM && cudaStreamSynchronize(stream) != cudaSuccess)) return QW_ECUDA;
    return status == QW_OK ? fence : status;
}
constexpr size_t QW_GATE_BYTES[3] = {557056, 589824, 720896};
constexpr size_t QW_DOWN_BYTES[3] = {720896, 720896, 860160};
constexpr int QW_INITIAL_SLOTS[3] = {8 * QW_EXPERTS, 7 * QW_EXPERTS, 0};
constexpr size_t qw_slot_bytes(int pool) { return 2 * QW_GATE_BYTES[pool] + QW_DOWN_BYTES[pool]; }

// The C ABI order mirrors Role in src/model/plan.rs.
enum DenseRole {
    AttnNorm, AttnDown, AttnUp, FfnNorm, FfnDown, FfnUp,
    Router, SharedRouter, SharedGate, SharedUp, SharedDown,
    GdnQkvGate, GdnBetaAlpha, GdnConv, GdnDt, GdnA, GdnNorm, GdnOut,
    QsaQ, QsaK, QsaV, QsaOut, QsaQNorm, QsaKNorm, IndexQ, IndexK, IndexQNorm, IndexKNorm,
    PleKey, PleValue, PleConv, PleKeyNorm, PleQueryNorm, PleConvNorm,
    HeadNorm, HeadDown, HeadUp, Head, QW_DENSE_ROLES,
};

struct QvJob;
struct QvPrefillJob;
struct QvProfile;
struct QvAdapt;
struct QvPrefill;
struct QvMoeStream;
struct QsaBatch;

struct alignas(64) QvTokenExchange {
    qw_token_input input;
    alignas(64) qw_token_output output;
    uint32_t routes[QW_LAYERS * QW_ROUTED / sizeof(uint32_t)];
    uint32_t tentative;
};

struct alignas(64) QvWindowExchange {
    qw_token_input input[QW_MAX_WINDOW];
    uint32_t tentative;
    alignas(64) qw_token_output output;
    uint32_t ids[QW_MAX_WINDOW];
};

struct QvDev {
    uint32_t position;
    uint32_t k;
    uint32_t job_counter;
    uint32_t prefill_counter;
    uint32_t n_miss_cur;
    uint32_t err;
    uint32_t gdn_oldest[30];
    uint32_t slot_gen;
    uint32_t n_rows[10];
    uint32_t contiguous[10];
    uint32_t n_miss_token;
    uint32_t routes[QW_LAYERS * QW_ROUTED / sizeof(uint32_t)];
    uint32_t* route_counts;
    uint64_t prefill_started_ns;
    uint32_t gdn_bank;
    uint32_t window_tentative;
};

struct qw_ctx {
    qw_config config;
    int cuda_ordinal;
    qw_budget budget;
    uint8_t* arena;
    QvDev* dev;
    void* kv;
    void* index;
    void* gdn;
    float* gdn_shadow;
    void* ple;
    uint8_t* scratch;
    void* checkpoint;
    void* window_checkpoint;
    QvJob* job;
    QvJob* job_host;
    QvPrefillJob* prefill_job;
    QvPrefillJob* prefill_job_host;
    QvProfile* profile;
    QvAdapt* adapt;
    QvPrefill* prefill;
    QvMoeStream* prefill_stream;
    size_t prefill_lease_bytes;
    QsaBatch* qsa_batch;
    float* layer_probe;
    float* prefill_mixed_probe;
    int prefill_mixed_rows;
    QvTokenExchange* host_token;
    QvTokenExchange* device_token;
    QvWindowExchange* host_window;
    QvWindowExchange* device_window;
    const uint8_t* host_expert_base;
    size_t host_expert_bytes;
    size_t host_expert_chunk;
    uint8_t* baseline_resident_device;
    uint8_t baseline_resident[QW_LAYERS][QW_EXPERTS];
    uint64_t baseline_expert_budget;
    const uint8_t* baseline_host_experts_device;
    unsigned long long* baseline_mapped_hits;
    uint8_t* baseline_mapped_staging;
    int32_t baseline_slots[QW_LAYERS][QW_EXPERTS];
    size_t baseline_pool_offset[3];
    int32_t* slot_table;
    uint8_t* pool[3];
    cudaStream_t compute, copy;
    cudaEvent_t copied, completed, graph_completed;
    cudaGraphExec_t decode_graph, ingest_graph;
    cudaGraphExec_t window_graphs[QW_MAX_WINDOW - 1];
    cudaGraphExec_t suffix_ingest_graphs[QW_MAX_WINDOW - 1];
    cudaGraphExec_t suffix_head_graphs[QW_MAX_WINDOW - 1];
    const void* dense[QW_LAYERS + 1][QW_DENSE_ROLES];
    int32_t staging[QW_LAYERS][QW_EXPERTS];
    bool occupied[3][24 * QW_EXPERTS];
    bool dense_ready, configured, published, failed;
    bool state_dirty, saved, eager, capture_routes;
    bool suffix_decode_math;
    bool job_awaiting_done;
    int test_cuda_failure_point;
    uint32_t host_position, saved_position;
    uint32_t gdn_bank, pending_window;
};

// The diagnostic allocator is reachable only through an explicitly armed one-shot test.
int qw_test_allocation_error();
inline int qw_inject_allocation_error(qw_ctx& ctx, int point) {
    if (ctx.test_cuda_failure_point != point) return QW_OK;
    ctx.test_cuda_failure_point = 0;
    return qw_test_allocation_error();
}

size_t qw_executor_scratch(int capacity, int max_window);
int qw_launch_token(qw_ctx&, bool head);
int qw_release_graphs(qw_ctx&);
void qw_adapt_drop(qw_ctx&);
int qw_prefill_prepare(qw_ctx&);
void qw_prefill_drop(qw_ctx&);
int qw_prefill_read_head(qw_ctx&, void* out);
void* qw_prefill_rollback_buffer(qw_ctx&);
void qw_prefill_publish_checkpoint(qw_ctx&);
int qw_checkpoint_state(qw_ctx&, int op, void* storage, bool rings_only = false);
int qw_restore_state(qw_ctx&, void* storage, bool rings_only = false);
int qw_accept_gdn_shadow(qw_ctx&);
