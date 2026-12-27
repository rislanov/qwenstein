#pragma once

#include "engine.cuh"
#include "common.cuh"

constexpr int qsa_layers = 10;
constexpr int qsa_window = 8;
constexpr int qsa_width = 2048;
constexpr int qsa_q_heads = 16;
constexpr int qsa_kv_heads = 2;
constexpr int qsa_head = 256;
constexpr int qsa_index_heads = 4;
constexpr int qsa_index = 128;
constexpr int qsa_pool = 4;
constexpr int qsa_top = 512;
constexpr int qsa_rows = qsa_top * qsa_pool + qsa_pool - 1;
constexpr int qsa_chunk = 128;
constexpr int qsa_parts = (qsa_rows + qsa_chunk - 1) / qsa_chunk;
constexpr int qsa_values = qsa_q_heads * qsa_head;
constexpr int qsa_row_blocks = qsa_head / QK8_0;
constexpr int qsa_kv_blocks = qsa_kv_heads * qsa_row_blocks;

struct QsaCache {
    block_q8_0* k;
    block_q8_0* v;
    half* pool;
    half* tail;
};

struct alignas(16) QsaScratch {
    block_q8_1 packed[qsa_window * qsa_values / QK8_1];
    float query_gate[qsa_window][2 * qsa_values];
    float key[qsa_window][qsa_kv_heads * qsa_head];
    float value[qsa_window][qsa_kv_heads * qsa_head];
    float index_query[qsa_window][qsa_index_heads * qsa_index];
    float index_key[qsa_window][qsa_index];
    float attention[qsa_window][qsa_values];
    float output[qsa_window][qsa_width];
    half raw_index[qsa_window][qsa_index];
};

struct QsaRows {
    float* query_gate;
    float* key;
    float* value;
    float* index_query;
    float* index_key;
    float* attention;
};

inline QsaRows qw_qsa_rows(QsaScratch* s) {
    return {s->query_gate[0], s->key[0], s->value[0], s->index_query[0], s->index_key[0], s->attention[0]};
}

struct alignas(16) QsaColumn {
    int rows[qsa_rows];
    int count;
    int contiguous;
    float probabilities[qsa_q_heads][qsa_rows];
    float inverse_mass[qsa_q_heads];
    float partial[qsa_parts][qsa_q_heads][qsa_head];
};

QsaCache qw_qsa_cache(const qw_ctx&, int layer);
int qw_prepare_qsa_rows(qw_ctx&, QsaRows, int layer, int nq, half* raw = nullptr);
int qw_qsa_project_input(qw_ctx&, const float* mixed, float* indexed, int nq);
int qw_qsa_finish_pools(qw_ctx&, int layer, const half* raw, int nq);
int qw_launch_qsa_prep(qw_ctx&, QsaScratch*, const float* mixed, int layer, int nq, half* raw = nullptr);
int qw_launch_qsa(qw_ctx&, QsaScratch*, const float* mixed, int layer, int nq, half* raw = nullptr);
void qw_qsa_scores(QvDev*, const QsaScratch*, QsaCache, float*, int groups, int nq, cudaStream_t);
void qw_qsa_select(QvDev*, QsaColumn*, const float*, int groups, int layer, int nq, cudaStream_t,
                    bool last = false);
void qw_qsa_attention(QvDev*, QsaScratch*, QsaColumn*, QsaCache, int nq, cudaStream_t);
void qw_qsa_attention_rows(QvDev*, QsaRows, QsaColumn*, QsaCache, int nq, cudaStream_t);
int qw_qsa_op(qw_ctx*, int op, int layer, const void* input, void* output);
