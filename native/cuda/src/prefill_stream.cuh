#pragma once

#include "c2.cuh"

struct QvMoeStream;

int qw_prefill_stream_prepare(qw_ctx&);
int qw_prefill_stream_layout(qw_ctx&);
int qw_prefill_layout_io(qw_ctx&, int rows, uint8_t*, size_t, size_t& used);
void qw_prefill_stream_drop(qw_ctx&);
void qw_emit_prefill_trace(const qw_ctx&, const QvMoeStream&);
int qw_open_prefill_stream(qw_ctx&, int rows, QvMoeStream**);
int qw_close_prefill_stream(qw_ctx&, QvMoeStream*);
int qw_prefill_stream_prefetch(qw_ctx&, QvMoeStream&, int layer);
int qw_prefill_stream_save(qw_ctx&, QvMoeStream&, int first, const float* mixed, const float* write_gate, int n);
int qw_prefill_stream_layer(qw_ctx&, QvMoeStream&, int layer, float* residual, uint32_t& misses,
                             int cpu_threshold);
