#pragma once

#include "qw.h"
#include <cuda_runtime_api.h>

struct QvDev;
int qw_mmq_pack_decode_q8(const float* x, void* packed, int k, int n, cudaStream_t stream);
int qw_mmq_pack_gdn_q8(const float* x, void* packed, int k, int n, QvDev*, cudaStream_t stream);
// Prepare once per bank. Keep tiles immutable for all projections with the same n and experts.
int qw_mmq_prepare_tiles(const int32_t* slots, const int32_t* offsets, void* tiles,
                         int n, int experts, cudaStream_t stream);
int qw_mmq_ids_q8k(int type, const void* pool, size_t slot_bytes, const int32_t* sorted_rows,
                    const float* x, void* packed, void* low_packed, const void* tiles,
                    float* output, float* correction, int m, int n, int k,
                    int experts, QvDev*, cudaStream_t stream, bool reuse_pack);

extern "C" {
QW_API size_t qw_mmq_packed_bytes(int k, int n);
QW_API size_t qw_mmq_tile_bytes(int n, int experts);
QW_API int qw_mmq_pack(int type, const float* x, const int32_t* rows, void* packed,
                 int k, int n, cudaStream_t stream);
QW_API int qw_mmq(int type, const void* weights, const void* packed, float* output,
            int m, int n, int k, cudaStream_t stream);

// Device offsets delimit expert segments in sorted_rows. The output uses the
// same compact order. A null sorted_rows selects an input already in compact
// order. Absent experts have slot -1 and no output is written.
QW_API int qw_mmq_ids(int type, const void* pool, size_t slot_bytes, const int32_t* slots,
                const int32_t* sorted_rows, const int32_t* offsets, const float* x,
                void* packed, void* tiles, float* output, int m, int n, int k,
                int experts, cudaStream_t stream);
QW_API int qw_mmq_time(int type, const void* weights, const void* packed, float* output,
                         int m, int n, int k, float* elapsed_us);
}
