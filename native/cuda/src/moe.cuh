#pragma once

#include "engine.cuh"
#include "common.cuh"

constexpr int moe_window = 8;
constexpr int moe_width = 2048;
constexpr int expert_hidden = 512;
constexpr int route_count = 8;

struct alignas(16) RouteScratch {
    float logits[moe_window][QW_EXPERTS];
    qw_route_observation columns[moe_window];
    block_q8_K activation[moe_window][moe_width / QK_K];
    block_q8_1 unit[moe_window][moe_width / QK8_1];
    float scale[moe_window][moe_width / QK_K];
};

struct alignas(16) SharedScratch {
    float gate[moe_window][expert_hidden];
    float up[moe_window][expert_hidden];
    float scale[moe_window];
    block_q8_1 activation[moe_window][expert_hidden / QK8_1];
    float out[moe_window][moe_width];
};

struct alignas(16) HitScratch {
    float gate[route_count * moe_window][expert_hidden];
    float up[route_count * moe_window][expert_hidden];
    struct IndexedActivation {
        block_q8_1 codes[route_count * moe_window][expert_hidden / QK8_1];
        float scale[route_count * moe_window][expert_hidden / QK_K];
    };
    using ExactActivation = block_q8_K[route_count][expert_hidden / QK_K];
    static_assert(sizeof(ExactActivation) <= sizeof(IndexedActivation));
    struct BaselineActivation {
        block_q8_1 codes[route_count][expert_hidden / QK8_1];
        float scale[route_count][expert_hidden / QK_K];
        ExactActivation exact;
    };
    static_assert(sizeof(BaselineActivation) <= sizeof(IndexedActivation));
    union {
        IndexedActivation indexed;
        BaselineActivation baseline_activation;
    };
    float out[route_count * moe_window][moe_width];
    float weighted[moe_window][moe_width];
};

struct alignas(16) MoeScratch {
    float mixed[moe_window][moe_width];
    block_q8_1 input_q[moe_window][moe_width / QK8_1];
    RouteScratch route;
    SharedScratch shared;
    HitScratch hit;
    float output[moe_window][moe_width];
};

int qw_launch_route(qw_ctx&, RouteScratch*, const float* mixed, int layer, int k);
int qw_route_rows(qw_ctx&, float* logits, qw_route_observation*, const float* mixed, int layer, int k,
                   bool capture);
int qw_launch_route_pack(qw_ctx&, RouteScratch*, const float* mixed, int k);
int qw_launch_shared(qw_ctx&, SharedScratch*, const float* mixed, const block_q8_1* packed, int layer, int k);
// Weights are ordered router, gate, up, down. Output down is unscaled.
extern "C" QW_API int qw_shared_batch(const void* const* weights, const float* mixed, int rows, void* packed,
                                       float* gate, float* up, float* down, float* scale, cudaStream_t stream);
int qw_launch_hits(qw_ctx&, HitScratch*, const RouteScratch*, int layer, int k,
                    const qw_route_observation* selected = nullptr);
int qw_launch_baseline_hits(qw_ctx&, HitScratch*, const RouteScratch*, int layer);
// The last two window observations are unused when there is only one input row.
constexpr int baseline_mapped_slot = -2;
constexpr int baseline_gpu_column = moe_window - 2;
constexpr int baseline_cpu_column = moe_window - 1;
inline bool qw_baseline_expert_step(const qw_ctx& ctx, int k) {
    return k == 1 && ctx.baseline_resident_device;
}
int qw_launch_merge(qw_ctx&, const RouteScratch*, const SharedScratch*, const float* hit, const float* cpu,
                     float* output, int k);
int qw_launch_moe(qw_ctx&, MoeScratch*, const float* mixed, int layer, int k, uint64_t* wait_ns = nullptr);
int qw_moe_op(qw_ctx*, int op, int layer, const void* input, void* output);
int qw_check_indexed(qw_ctx&, MoeScratch*, int layer, qw_indexed_comparison&);
