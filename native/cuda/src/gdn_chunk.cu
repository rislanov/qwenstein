#include "gdn.cuh"
#include "mmq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace {
constexpr int chunk = 64;
constexpr int key_heads = 16;
constexpr int ring_slots = 3;
constexpr int scan_rows = 16;
constexpr int reference_rows = 32;
constexpr int threads = 256;
constexpr int qkvz_width = gdn_qkv + gdn_values;
constexpr size_t matrix_words = gdn_heads * gdn_head_width * gdn_head_width;
constexpr float inv_sqrt_head = 0.0883883461f;

struct Prepared {
    float raw_u[chunk][gdn_head_width];
    float w[chunk][gdn_head_width];
    float p[chunk][chunk];
    float prefix[chunk], ending[chunk];
    float decay;
};

struct PrepShared {
    union {
        struct {
            float key[chunk][gdn_head_width + 1];
            float query[chunk][gdn_head_width + 1];
        } vectors;
        float solved[chunk][2 * gdn_head_width];
    };
    float a[chunk][chunk];
    float g[chunk], beta[chunk];
};

// Both SM 8.6 and 8.9 allow 99 KiB per block with dynamic shared memory opt-in.
static_assert(sizeof(PrepShared) <= 99 * 1024);

struct Work {
    float* qkvz;
    float* beta_alpha;
    float* filtered;
    float* log_decay;
    float* beta;
    Prepared* prep;
    float* core;
    float* activated;
    float* projected;
    void* packed;
};

size_t float_words(int n) {
    return size_t(n) * (qkvz_width + 4 * gdn_heads + gdn_qkv + 2 * gdn_values + gdn_width);
}

Work layout(void* memory, int n) {
    auto* p = static_cast<float*>(memory);
    const auto take = [&p, n](size_t width) {
        float* output = p;
        p += width * n;
        return output;
    };
    Work w{};
    w.qkvz = take(qkvz_width);
    w.beta_alpha = take(2 * gdn_heads);
    w.filtered = take(gdn_qkv);
    w.log_decay = take(gdn_heads);
    w.beta = take(gdn_heads);
    w.core = take(gdn_values);
    w.activated = take(gdn_values);
    w.projected = take(gdn_width);
    w.prep = reinterpret_cast<Prepared*>(p);
    w.packed = w.prep + (n + chunk - 1) / chunk * gdn_heads;
    return w;
}

__device__ float logistic(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float sum128(float x, float* shared) {
    x = warp_reduce_sum<32>(x);
    const int tid = threadIdx.x;
    if (tid % 32 == 0) shared[tid / 32] = x;
    __syncthreads();
    return (shared[0] + shared[1]) + (shared[2] + shared[3]);
}

__global__ void k_gdn_conv_batch(const float* taps, const float* ring, const float* bias, const float* coeff,
                                 Work w, const QvDev* dev, int recurrent) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int channel = blockIdx.x * gdn_head_width + lane;
    const float4 coef = reinterpret_cast<const float4*>(taps)[channel];
    const int oldest = dev->gdn_oldest[recurrent];
    const auto history = [&](int t) {
        return t < 0 ? ring[(oldest + t + ring_slots) % ring_slots * gdn_qkv + channel]
                     : w.qkvz[t * qkvz_width + channel];
    };
    float value = __fmul_rn(coef.x, history(row - 3));
    value += __fmul_rn(coef.y, history(row - 2));
    value += __fmul_rn(coef.z, history(row - 1));
    value += __fmul_rn(coef.w, w.qkvz[row * qkvz_width + channel]);
    value *= logistic(value);
    if (blockIdx.x < 2 * key_heads) {
        __shared__ float sums[4];
        const float total = sum128(__fmul_rn(value, value), sums);
        const float scale = 1.0f / sqrtf(total / gdn_head_width + 1e-6f / gdn_head_width);
        value = (value * scale) * inv_sqrt_head;
    }
    w.filtered[row * gdn_qkv + channel] = value;
    if (blockIdx.x == 0 && lane < gdn_heads) {
        const float* ba = w.beta_alpha + row * 2 * gdn_heads;
        const float alpha = ba[gdn_heads + lane] + bias[lane];
        const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
        w.log_decay[row * gdn_heads + lane] = softplus * coeff[lane];
        w.beta[row * gdn_heads + lane] = logistic(ba[lane]);
    }
}

__global__ void k_gdn_store_ring(float* ring, const float* raw, int n, const QvDev* dev, int recurrent) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int oldest = dev->gdn_oldest[recurrent];
    for (int t = max(0, n - ring_slots); t < n; ++t) {
        ring[(oldest + t) % ring_slots * gdn_qkv + c] = raw[t * qkvz_width + c];
    }
}

__global__ void k_gdn_advance_ring(QvDev* dev, int recurrent, int n) {
    dev->gdn_oldest[recurrent] = (dev->gdn_oldest[recurrent] + n) % ring_slots;
}

__global__ void k_gdn_chunk_prep(Work w, int n) {
    const int block = blockIdx.x;
    const int start = block * chunk;
    const int count = min(chunk, n - start);
    const int head = blockIdx.y;
    const int kh = head % key_heads;
    const int tid = threadIdx.x;
    auto& out = w.prep[block * gdn_heads + head];
    extern __shared__ __align__(16) unsigned char shared[];
    auto& s = *reinterpret_cast<PrepShared*>(shared);
    if (tid == 0) {
        float decay = 0.0f;
        for (int t = 0; t < count; ++t) {
            decay += w.log_decay[(start + t) * gdn_heads + head];
            s.g[t] = decay;
        }
        out.decay = expf(decay);
    }
    if (tid < count) s.beta[tid] = w.beta[(start + tid) * gdn_heads + head];
    for (int i = tid; i < count * gdn_head_width; i += threads) {
        const int t = i / gdn_head_width;
        const int d = i % gdn_head_width;
        const float* row = w.filtered + (start + t) * gdn_qkv;
        s.vectors.key[t][d] = row[(key_heads + kh) * gdn_head_width + d];
        s.vectors.query[t][d] = row[kh * gdn_head_width + d];
    }
    __syncthreads();
    if (tid < count) {
        out.prefix[tid] = expf(s.g[tid]);
        out.ending[tid] = expf(s.g[count - 1] - s.g[tid]);
    }
    for (int i = tid; i < count * chunk; i += threads) {
        const int t = i / chunk;
        const int prev = i % chunk;
        if (prev > t) continue;
        float kk = 0.0f, qk = 0.0f;
        for (int d = 0; d < gdn_head_width; ++d) {
            const float key = s.vectors.key[prev][d];
            kk = fmaf(s.vectors.key[t][d], key, kk);
            qk = fmaf(s.vectors.query[t][d], key, qk);
        }
        const float decay = expf(s.g[t] - s.g[prev]);
        s.a[t][prev] = s.beta[t] * decay * kk;
        out.p[t][prev] = decay * qk;
    }
    __syncthreads();

    // Each lane solves one independent column of the two triangular systems.
    const int d = tid % gdn_head_width;
    const bool value = tid < gdn_head_width;
    for (int t = 0; t < count; ++t) {
        const float* row = w.filtered + (start + t) * gdn_qkv;
        float x = value ? s.beta[t] * row[(2 * key_heads + head) * gdn_head_width + d]
                        : s.beta[t] * expf(s.g[t]) * row[(key_heads + kh) * gdn_head_width + d];
        for (int i = 0; i < t; ++i) x = fmaf(-s.a[t][i], s.solved[i][tid], x);
        s.solved[t][tid] = x;
        if (value) out.raw_u[t][d] = x;
        else out.w[t][d] = x;
    }
}

__global__ void k_gdn_chunk_scan(float* matrix, Work w, int n) {
    const int head = blockIdx.y;
    const int kh = head % key_heads;
    const int first_row = blockIdx.x * scan_rows;
    const int tid = threadIdx.x;
    auto* rows = matrix + (head * gdn_head_width + first_row) * gdn_head_width;
    __shared__ float state[scan_rows][gdn_head_width + 1];
    __shared__ float u[chunk][scan_rows];
    __shared__ float query_dot[chunk][scan_rows];
    for (int i = tid; i < scan_rows * gdn_head_width; i += threads) {
        state[i / gdn_head_width][i % gdn_head_width] = rows[i];
    }
    __syncthreads();
    for (int start = 0; start < n; start += chunk) {
        const int count = min(chunk, n - start);
        const auto& prep = w.prep[start / chunk * gdn_heads + head];
        for (int i = tid; i < count * scan_rows; i += threads) {
            const int t = i / scan_rows;
            const int r = i % scan_rows;
            const auto* query = w.filtered + (start + t) * gdn_qkv + kh * gdn_head_width;
            float correction = 0.0f;
            float x = 0.0f;
            for (int d = 0; d < gdn_head_width; ++d) {
                const float value = state[r][d];
                correction = fmaf(value, prep.w[t][d], correction);
                x = fmaf(value, query[d], x);
            }
            u[t][r] = prep.raw_u[t][first_row + r] - correction;
            query_dot[t][r] = x;
        }
        __syncthreads();
        for (int i = tid; i < count * scan_rows; i += threads) {
            const int t = i / scan_rows;
            const int r = i % scan_rows;
            float x = query_dot[t][r] * prep.prefix[t];
            for (int j = 0; j <= t; ++j) x = fmaf(prep.p[t][j], u[j][r], x);
            w.core[(start + t) * gdn_values + head * gdn_head_width + first_row + r] = x * inv_sqrt_head;
        }
        __syncthreads();
        // Each scaled update is reused by all columns of the same state row.
        for (int i = tid; i < count * scan_rows; i += threads) {
            const int t = i / scan_rows;
            const int r = i % scan_rows;
            u[t][r] = __fmul_rn(prep.ending[t], u[t][r]);
        }
        __syncthreads();
        for (int i = tid; i < scan_rows * gdn_head_width; i += threads) {
            const int r = i / gdn_head_width;
            const int d = i % gdn_head_width;
            float x = prep.decay * state[r][d];
            const auto* key = w.filtered + start * gdn_qkv + (key_heads + kh) * gdn_head_width + d;
            for (int t = 0; t < count; ++t) {
                x = fmaf(u[t][r], key[t * gdn_qkv], x);
            }
            state[r][d] = x;
        }
        __syncthreads();
    }
    for (int i = tid; i < scan_rows * gdn_head_width; i += threads) {
        rows[i] = state[i / gdn_head_width][i % gdn_head_width];
    }
}

__global__ void k_gdn_finish_batch(const float* norm, Work w, QvDev* dev) {
    const int col = blockIdx.y;
    const int d = threadIdx.x;
    const int i = blockIdx.x * gdn_head_width + d;
    const float value = w.core[col * gdn_values + i];
    __shared__ float sums[4];
    const float squares = sum128(__fmul_rn(value, value), sums);
    const float scale = 1.0f / sqrtf(squares / gdn_head_width + 1e-6f);
    const float z = w.qkvz[col * qkvz_width + gdn_qkv + i];
    const float output = (value * scale * norm[d]) * logistic(z);
    if (!isfinite(output)) atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
    w.activated[col * gdn_values + i] = isfinite(output) ? output : 0.0f;
}

int checked_launch() { return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA; }
}

size_t qw_gdn_chunk_scratch(int n) {
    return sizeof(float) * float_words(n) + sizeof(Prepared) * ((n + chunk - 1) / chunk) * gdn_heads
        + qw_mmq_packed_bytes(gdn_values, n);
}

int qw_launch_gdn_chunk(qw_ctx& ctx, void* work, size_t bytes, const float* mixed, int layer, int n,
                         GdnChunkResult& result) {
    if (layer < 0 || layer >= QW_LAYERS || layer % 4 == 3 || n < 1 || n > gdn_prefill_tile ||
        bytes < qw_gdn_chunk_scratch(n)) return QW_EINVAL;
    const auto stream = ctx.compute;
    const auto& weights = ctx.dense[layer + 1];
    auto w = layout(work, n);
    int status = qw_mmq_pack_gdn_q8(mixed, w.packed, gdn_width, n, ctx.dev, stream);
    if (status != QW_OK) return status;
    status = qw_mmq(GGML_TYPE_Q8_0, weights[GdnQkvGate], w.packed, w.qkvz, qkvz_width, n, gdn_width, stream);
    if (status == QW_OK) {
        status = qw_mmq(GGML_TYPE_Q8_0, weights[GdnBetaAlpha], w.packed, w.beta_alpha, 2 * gdn_heads, n,
                          gdn_width, stream);
    }
    if (status != QW_OK) return status;

    const int recurrent = layer - layer / 4;
    float* matrix = qw_active_gdn(ctx) + recurrent * matrix_words;
    float* ring = qw_gdn_ring(ctx) + recurrent * ring_slots * gdn_qkv;
    k_gdn_conv_batch<<<dim3(gdn_qkv / gdn_head_width, n), gdn_head_width, 0, stream>>>(
        static_cast<const float*>(weights[GdnConv]), ring, static_cast<const float*>(weights[GdnDt]),
        static_cast<const float*>(weights[GdnA]), w, ctx.dev, recurrent);
    if (checked_launch() != QW_OK) return QW_ECUDA;
    k_gdn_store_ring<<<gdn_qkv / threads, threads, 0, stream>>>(ring, w.qkvz, n, ctx.dev, recurrent);
    if (checked_launch() != QW_OK) return QW_ECUDA;
    k_gdn_advance_ring<<<1, 1, 0, stream>>>(ctx.dev, recurrent, n);
    if (checked_launch() != QW_OK ||
        cudaFuncSetAttribute(k_gdn_chunk_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PrepShared)) !=
            cudaSuccess) return QW_ECUDA;
    k_gdn_chunk_prep<<<dim3((n + chunk - 1) / chunk, gdn_heads), threads, sizeof(PrepShared), stream>>>(w, n);
    if (checked_launch() != QW_OK) return QW_ECUDA;
    k_gdn_chunk_scan<<<dim3(gdn_head_width / scan_rows, gdn_heads), threads, 0, stream>>>(matrix, w, n);
    if (checked_launch() != QW_OK) return QW_ECUDA;
    k_gdn_finish_batch<<<dim3(gdn_heads, n), gdn_head_width, 0, stream>>>(
        static_cast<const float*>(weights[GdnNorm]), w, ctx.dev);
    if (checked_launch() != QW_OK) return QW_ECUDA;
    status = qw_mmq_pack_gdn_q8(w.activated, w.packed, gdn_values, n, ctx.dev, stream);
    if (status != QW_OK) return status;
    status = qw_mmq(GGML_TYPE_Q8_0, weights[GdnOut], w.packed, w.projected, gdn_width, n, gdn_values, stream);
    if (status == QW_OK) result = {w.qkvz, w.beta_alpha, w.filtered, w.core, w.projected};
    return status;
}

namespace {
struct Snapshot {
    float matrix[matrix_words];
    float ring[ring_slots * gdn_qkv];
    uint32_t oldest;
};

template<class T>
struct DeviceBuffer {
    T* ptr{};
    bool open(size_t count) { return cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess; }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
};

struct LayerState {
    qw_ctx& ctx;
    float* matrix;
    float* ring;
    uint32_t* oldest;

    bool copy(Snapshot* snapshot, bool restore) const {
        const auto slice = [&](void* state, void* saved, size_t bytes) {
            return cudaMemcpyAsync(restore ? state : saved, restore ? saved : state, bytes,
                                   cudaMemcpyDeviceToDevice, ctx.compute) == cudaSuccess;
        };
        return slice(matrix, snapshot->matrix, sizeof(snapshot->matrix)) &&
            slice(ring, snapshot->ring, sizeof(snapshot->ring)) &&
            slice(oldest, &snapshot->oldest, sizeof(snapshot->oldest));
    }

    bool reset() const {
        return cudaMemsetAsync(matrix, 0, sizeof(Snapshot::matrix), ctx.compute) == cudaSuccess &&
            cudaMemsetAsync(ring, 0, sizeof(Snapshot::ring), ctx.compute) == cudaSuccess &&
            cudaMemsetAsync(oldest, 0, sizeof(Snapshot::oldest), ctx.compute) == cudaSuccess &&
            cudaMemsetAsync(&ctx.dev->err, 0, sizeof(ctx.dev->err), ctx.compute) == cudaSuccess;
    }
};

struct Vectors {
    double product{}, chunk_norm{}, scalar_norm{}, delta{};

    void add(const float* candidate, const float* control, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const double c = candidate[i];
            const double s = control[i];
            product += c * s;
            chunk_norm += c * c;
            scalar_norm += s * s;
            delta += (c - s) * (c - s);
        }
    }
    double cosine() const { return product / std::sqrt(chunk_norm * scalar_norm); }
    double rel() const { return std::sqrt(delta / scalar_norm); }
};

__global__ void start_fp64(double* matrix, const float* initial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    matrix[i] = initial[i];
}

__device__ double reduce_fp64(double x) {
    for (int offset = 16; offset > 0; offset /= 2) x += __shfl_down_sync(0xffffffffu, x, offset);
    return __shfl_sync(0xffffffffu, x, 0);
}

__global__ void reference_fp64(double* matrix, double* output, Work work, int n) {
    constexpr int rows_per_warp = 4;
    constexpr int lanes = 32;
    constexpr int lanes_per_row = gdn_head_width / lanes;
    constexpr double inverse_sqrt_128 = 0.08838834764831844055;
    const int head = blockIdx.y;
    const int kh = head % key_heads;
    const int lane = threadIdx.x % lanes;
    const int first_row = blockIdx.x * reference_rows + threadIdx.x / lanes * rows_per_warp;
    auto* original = matrix + (head * gdn_head_width + first_row) * gdn_head_width;
    double state[rows_per_warp][lanes_per_row];
    #pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        #pragma unroll
        for (int j = 0; j < lanes_per_row; ++j) {
            state[r][j] = original[r * gdn_head_width + lane * lanes_per_row + j];
        }
    }

    for (int t = 0; t < n; ++t) {
        const float* row = work.filtered + t * gdn_qkv;
        const float* key = row + (key_heads + kh) * gdn_head_width + lane * lanes_per_row;
        const float* query = row + kh * gdn_head_width + lane * lanes_per_row;
        const float* v = row + (2 * key_heads + head) * gdn_head_width + first_row;
        const double local = lane == 0 ? exp(double(work.log_decay[t * gdn_heads + head])) : 0.0;
        const double decay = __shfl_sync(0xffffffffu, local, 0);
        const double beta = work.beta[t * gdn_heads + head];
        #pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            double dot = 0.0;
            #pragma unroll
            for (int j = 0; j < lanes_per_row; ++j) {
                state[r][j] *= decay;
                dot += state[r][j] * double(key[j]);
            }
            const double residual = (double(v[r]) - reduce_fp64(dot)) * beta;
            double projected = 0.0;
            #pragma unroll
            for (int j = 0; j < lanes_per_row; ++j) {
                state[r][j] += residual * double(key[j]);
                projected += state[r][j] * double(query[j]);
            }
            projected = reduce_fp64(projected);
            if (lane == 0) output[t * gdn_values + head * gdn_head_width + first_row + r] = projected * inverse_sqrt_128;
        }
    }
    #pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        #pragma unroll
        for (int j = 0; j < lanes_per_row; ++j) {
            original[r * gdn_head_width + lane * lanes_per_row + j] = state[r][j];
        }
    }
}

struct ExactError {
    double norm{}, chunk_error{}, scalar_error{};

    void add(size_t count, const double* exact, const float* candidate, const float* ref) {
        for (size_t i = 0; i < count; ++i) {
            const double c = double(candidate[i]) - exact[i];
            const double r = double(ref[i]) - exact[i];
            norm += exact[i] * exact[i];
            chunk_error += c * c;
            scalar_error += r * r;
        }
    }
};
}
int qw_gdn_chunk_compare(qw_ctx& ctx, int layer, const qw_gdn_chunk_input& input,
                           qw_gdn_chunk_observation& out) {
    if (!input.mixed || input.rows == 0 || input.rows > 4096 || input.warm > 100 ||
        ctx.host_position != 0 || ctx.saved || ctx.state_dirty) return QW_EINVAL;
    const int rows = input.rows;
    const int warm = input.warm;
    const int cols = std::min(rows, gdn_prefill_tile);
    const auto stream = ctx.compute;
    const size_t workspace_bytes = qw_gdn_chunk_scratch(cols);
    DeviceBuffer<float> x, reference;
    DeviceBuffer<double> accurate, accurate_state;
    DeviceBuffer<uint8_t> workspace;
    DeviceBuffer<Snapshot> saved;
    if (!x.open(size_t(rows + warm) * gdn_width) || !reference.open(size_t(cols) * gdn_values) ||
        !workspace.open(workspace_bytes) || !saved.open(2) || !accurate.open(size_t(cols) * gdn_values) ||
        !accurate_state.open(matrix_words)) return QW_ENOMEM;

    try {
        auto before = std::make_unique<Snapshot>();
        auto after = std::make_unique<Snapshot>();
        std::vector<float> candidate(cols * gdn_values), scalar(cols * gdn_values);
        std::vector<double> exact(cols * gdn_values);
        const auto copy = [stream](void* to, const void* from, size_t bytes) {
            return cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        };
        const int recurrent = layer - layer / 4;
        const LayerState active{ctx, qw_active_gdn(ctx) + recurrent * matrix_words,
                                 qw_gdn_ring(ctx) + recurrent * ring_slots * gdn_qkv,
                                 &ctx.dev->gdn_oldest[recurrent]};
        auto* scalar_work = reinterpret_cast<GdnScratch*>(ctx.scratch);
        if (!active.reset() ||
            cudaMemcpyAsync(x.ptr, input.mixed, size_t(rows + warm) * gdn_width * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return QW_ECUDA;
        for (int t = 0; t < warm; ++t) {
            const int status = qw_launch_gdn(ctx, scalar_work, x.ptr + t * gdn_width, layer, 1);
            if (status != QW_OK) return status;
        }
        if (!active.copy(saved.ptr, false) || !active.copy(saved.ptr + 1, false)) return QW_ECUDA;
        start_fp64<<<matrix_words / threads, threads, 0, stream>>>(accurate_state.ptr, active.matrix);
        if (checked_launch() != QW_OK) return QW_ECUDA;
        ExactError errors;
        Vectors metrics;
        GdnChunkResult result{};
        int last = 0;
        for (int start = 0; start < rows; start += cols) {
            const int n = std::min(cols, rows - start);
            last = n - 1;
            if (!active.copy(saved.ptr, true)) return QW_ECUDA;
            const int status = qw_launch_gdn_chunk(ctx, workspace.ptr, workspace_bytes,
                                                    x.ptr + size_t(warm + start) * gdn_width, layer, n, result);
            if (status != QW_OK) return status;
            const Work w = layout(workspace.ptr, n);
            reference_fp64<<<dim3(gdn_head_width / reference_rows, gdn_heads), threads, 0, stream>>>(
                accurate_state.ptr, accurate.ptr, w, n);
            if (checked_launch() != QW_OK) return QW_ECUDA;
            if (!active.copy(saved.ptr, false) ||
                !copy(candidate.data(), result.core, n * gdn_values * sizeof(float)) ||
                !copy(exact.data(), accurate.ptr, n * gdn_values * sizeof(double)) ||
                !active.copy(saved.ptr + 1, true)) return QW_ECUDA;

            for (int t = 0; t < n; ++t) {
                const int stepped = qw_launch_gdn_scan_raw(ctx, scalar_work, result.qkvz + t * qkvz_width,
                    result.beta_alpha + t * 2 * gdn_heads, layer, reference.ptr + t * gdn_values);
                if (stepped != QW_OK) return stepped;
            }
            if (!active.copy(saved.ptr + 1, false) ||
                !copy(scalar.data(), reference.ptr, n * gdn_values * sizeof(float)) ||
                cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
            metrics.add(candidate.data(), scalar.data(), n * gdn_values);
            errors.add(n * gdn_values, exact.data(), candidate.data(), scalar.data());
        }
        if (!copy(after.get(), saved.ptr, sizeof(Snapshot)) ||
            !copy(before.get(), saved.ptr + 1, sizeof(Snapshot)) || cudaStreamSynchronize(stream) != cudaSuccess) {
            return QW_ECUDA;
        }
        Vectors state_metric;
        state_metric.add(after->matrix, before->matrix, matrix_words);
        out.cosine = metrics.cosine();
        out.rel_chunk = std::sqrt(errors.chunk_error / errors.norm);
        out.rel_scalar = std::sqrt(errors.scalar_error / errors.norm);
        out.rel_between = metrics.rel();
        out.state_rel = state_metric.rel();
        out.ring_exact = std::memcmp(after->ring, before->ring, sizeof(after->ring)) == 0;
        out.cursor_exact = after->oldest == before->oldest;
        const float* qkvz = result.qkvz + last * qkvz_width;
        const float* ba = result.beta_alpha + last * 2 * gdn_heads;
        if (!active.copy(saved.ptr, true)) return QW_ECUDA;
        int status = qw_launch_gdn_scan_raw(ctx, scalar_work, qkvz, ba, layer, reference.ptr);
        if (status != QW_OK) return status;
        if (!copy(candidate.data(), reference.ptr, gdn_values * sizeof(float)) || !active.copy(saved.ptr + 1, true)) {
            return QW_ECUDA;
        }
        status = qw_launch_gdn_scan_raw(ctx, scalar_work, qkvz, ba, layer, reference.ptr);
        if (status != QW_OK) return status;
        uint32_t error = 0;
        if (!copy(scalar.data(), reference.ptr, gdn_values * sizeof(float)) ||
            !copy(&error, &ctx.dev->err, sizeof(error)) || cudaStreamSynchronize(stream) != cudaSuccess) {
            return QW_ECUDA;
        }
        Vectors continuation;
        continuation.add(candidate.data(), scalar.data(), gdn_values);
        out.next_cosine = continuation.cosine();
        out.next_rel = continuation.rel();
        return static_cast<int>(error);
    } catch (const std::bad_alloc&) {
        return QW_ENOMEM;
    }
}
