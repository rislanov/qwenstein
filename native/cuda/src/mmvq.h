#pragma once

#include "qw.h"
#include <cuda_runtime_api.h>

extern "C" {
// x/xq and y are column-major. For ncols > 1, xq and y have room for
// eight columns and the caller zeroes unused input columns.
QW_API int qw_quantize_q8_1(const float* x, void* xq, int k, int ncols, cudaStream_t stream);
QW_API int qw_mmvq(int type, const void* weights, int64_t row_stride, const void* xq,
                     float* y, int k, int m, int ncols, cudaStream_t stream);
// Each input column chooses one slot. Negative IDs produce a zero vector.
QW_API int qw_mmvq_ids(int type, const void* slots, int64_t row_stride, const void* xq,
                         const int32_t* ids, float* y, int k, int m, int ncols, cudaStream_t stream);
QW_API int qw_gemv_bf16(const void* weights, const float* x, float* y,
                          int k, int m, int ncols, cudaStream_t stream);
QW_API int qw_gemv_f32(const float* weights, const float* x, float* y,
                         int k, int m, int ncols, cudaStream_t stream);
}

int qw_mmvq_q8(const void* weights, int64_t stride, const void* xq, float* y,
                int k, int m, int ncols, cudaStream_t stream, bool scalar_columns);

// Ada scalar HC up projection with its four-stream mix epilogue.
int qw_mmvq_hc_up_mix(const void* weights, const void* xq, const float* normalized,
                        float* mixed, cudaStream_t stream);
int qw_mmvq_hc_up_mix_window(const void* weights, const void* xq, const float* normalized,
                              float* mixed, int k, cudaStream_t stream);
