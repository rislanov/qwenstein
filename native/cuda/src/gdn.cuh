#pragma once

#include "engine.cuh"
#include "common.cuh"

constexpr int gdn_columns = 8;
constexpr int gdn_width = 2048;
constexpr int gdn_heads = 32;
constexpr int gdn_head_width = 128;
constexpr int gdn_qkv = 8192;
constexpr int gdn_values = gdn_heads * gdn_head_width;
constexpr int gdn_prefill_tile = 512;
constexpr int gdn_state_layers = 30;
constexpr int gdn_ring_slots = 3;
constexpr size_t gdn_matrix_bytes = size_t(gdn_state_layers) * gdn_values * gdn_head_width * sizeof(float);
constexpr size_t gdn_ring_bytes = size_t(gdn_state_layers) * gdn_ring_slots * gdn_qkv * sizeof(float);

inline float* qw_active_gdn(const qw_ctx& ctx) {
    return ctx.gdn_bank == 0 ? static_cast<float*>(ctx.gdn) : ctx.gdn_shadow;
}

inline float* qw_gdn_ring(const qw_ctx& ctx) {
    return static_cast<float*>(ctx.gdn) + gdn_matrix_bytes / sizeof(float);
}

struct alignas(16) GdnScratch {
    float mixed[gdn_columns][gdn_width];
    block_q8_1 packed[gdn_columns * gdn_values / QK8_1];
    float qkvz[gdn_columns][gdn_qkv + gdn_values];
    float beta_alpha[gdn_columns][2 * gdn_heads];
    float filtered[gdn_columns][gdn_qkv];
    float core[gdn_columns][gdn_values];
    float activated[gdn_columns][gdn_values];
    float output[gdn_columns][gdn_width];
    float diagnostic_residual[4 * gdn_width];
    float diagnostic_write_gate[4];
};

int qw_launch_gdn(qw_ctx&, GdnScratch*, const float* mixed, int layer, int k);
int qw_launch_gdn_scan_raw(qw_ctx&, GdnScratch*, const float* qkvz, const float* beta_alpha,
                            int layer, float* core);
int qw_gdn_op(qw_ctx*, int op, int layer, const void* input, void* output);
int qw_gdn_chunk_compare(qw_ctx&, int layer, const qw_gdn_chunk_input&, qw_gdn_chunk_observation&);

struct GdnChunkResult {
    const float* qkvz;
    const float* beta_alpha;
    const float* filtered;
    const float* core;
    const float* output;
};

size_t qw_gdn_chunk_scratch(int n);
int qw_launch_gdn_chunk(qw_ctx&, void* workspace, size_t bytes, const float* mixed, int layer, int n,
                         GdnChunkResult&);
