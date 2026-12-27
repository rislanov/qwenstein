#pragma once

#include "qsa.cuh"

constexpr int qsa_projection_tile = 256;
constexpr int qsa_attention_tile = 128;

constexpr int qsa_max_splits = 15;
struct QsaTile {
    // All projection reductions finish on the compute stream before selection starts.
    union {
        QsaColumn columns[qsa_attention_tile];
        float partials[qsa_max_splits * qsa_projection_tile * qsa_index_heads * qsa_index];
    };
    float keys[qsa_projection_tile * qsa_kv_heads * qsa_head];
    float values[qsa_projection_tile * qsa_kv_heads * qsa_head];
    float index_keys[qsa_projection_tile * qsa_index];
    float attention[qsa_attention_tile * qsa_values];
    float output[qsa_attention_tile * qsa_width];
};

static_assert(sizeof(QsaTile::partials) <= sizeof(QsaTile::columns));

int qw_capture_qsa_mixed(qw_ctx*, int layer, const qw_qsa_mixed_input*, float*);
int qw_qsa_batch_prepare(qw_ctx&);
int qw_qsa_batch_load(qw_ctx&);
void qw_qsa_batch_drop(qw_ctx&);
int qw_qsa_batch_reserve(qw_ctx&, int rows, int groups);
size_t qw_qsa_batch_workspace_bytes(int rows, int groups);
int qw_qsa_batch_bind(qw_ctx&, int rows, int groups, uint8_t* workspace, size_t bytes);
void qw_qsa_batch_end_diagnostic(qw_ctx&);
int qw_qsa_batch_project(qw_ctx&, QsaTile&, void* packed, const float* mixed, const float* write_gate,
                          int layer, int first, int rows);
int qw_qsa_batch_pool(qw_ctx&, int layer, int rows);
int qw_qsa_batch_attend(qw_ctx&, QsaTile&, void* packed, int layer, int first, int rows,
                         int visible, const float** write_gate);
