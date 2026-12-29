#include "qsa.cuh"
#include "diagnostic.cuh"
#include "doorbell.cuh"

#include <algorithm>
#include <cstdio>
#include <new>

namespace {
constexpr int threads = 256;

__device__ uint32_t hash(uint32_t index) {
    index ^= index >> 16;
    index *= 0x7feb352du;
    index ^= index >> 15;
    index *= 0x846ca68bu;
    return index ^ (index >> 16);
}

__device__ float component(uint32_t index) {
    return (static_cast<int>(hash(index) & 1023u) - 512) * (1.0f / 1024.0f);
}

__global__ void fill_probe(QsaCache cache, QsaScratch* scratch, int groups) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < groups * qsa_index) cache.pool[index] = __float2half(component(index + 17));
    if (index < qsa_index_heads * qsa_index) scratch->index_query[0][index] = component(index + 1234567);
    if (index < 2 * qsa_values) scratch->query_gate[0][index] = component(index + 2345678);
    if (index >= groups * qsa_pool * qsa_kv_blocks) return;
    block_q8_0 key, value;
    key.d = __float2half((1.0f + 0.25f * component(index + 901)) / 256.0f);
    value.d = __float2half((1.0f + 0.25f * component(index + 10929)) / 256.0f);
    for (uint32_t lane = 0; lane < QK8_0; ++lane) {
        const uint32_t key_hash = hash(index * QK8_0 + lane + 3127);
        const uint32_t value_hash = hash(index * QK8_0 + lane + 413963);
        key.qs[lane] = static_cast<int>(key_hash % 255) - 127;
        value.qs[lane] = static_cast<int>(value_hash % 255) - 127;
    }
    cache.k[index] = key;
    cache.v[index] = value;
}

template<class T> struct Storage {
    T* value{};
    bool allocate(size_t count = 1) { return cudaMalloc(&value, count * sizeof(T)) == cudaSuccess; }
    ~Storage() { if (value) cudaFree(value); }
};

struct Stream {
    cudaStream_t value{};
    ~Stream() {
        if (value) {
            cudaStreamSynchronize(value);
            cudaStreamDestroy(value);
        }
    }
};

template<class T>
cudaError_t tile_rows(T* data, size_t written, size_t target, cudaStream_t stream) {
    while (written < target) {
        // Copy an already populated prefix into a disjoint range.
        const size_t step = std::min(written, target - written);
        const auto status = cudaMemcpyAsync(data + written, data, step * sizeof(T), cudaMemcpyDeviceToDevice, stream);
        if (status != cudaSuccess) return status;
        written += step;
    }
    return cudaSuccess;
}

__global__ void advance_to_synthetic_depth(QvDev* dev, uint32_t depth) { dev->position = depth; }
}

int qw_synthetic_depth(qw_ctx* ctx, uint32_t depth) {
    if (!ctx || !ctx->published || ctx->failed || ctx->state_dirty || ctx->adapt || ctx->capture_routes ||
        ctx->host_position < qsa_pool || ctx->host_position % qsa_pool || depth % qsa_pool ||
        depth <= ctx->host_position || depth >= ctx->config.capacity) return QW_EINVAL;
    const uint32_t prefix = ctx->host_position;
    const auto stream = ctx->compute;
    const auto fail = [&] {
        cudaStreamSynchronize(stream);
        ctx->failed = true;
        return QW_ECUDA;
    };
    for (int layer = qsa_pool - 1; layer < QW_LAYERS; layer += qsa_pool) {
        const auto cache = qw_qsa_cache(*ctx, layer);
        if (tile_rows(cache.k, size_t(prefix) * qsa_kv_blocks, size_t(depth) * qsa_kv_blocks, stream) != cudaSuccess ||
            tile_rows(cache.v, size_t(prefix) * qsa_kv_blocks, size_t(depth) * qsa_kv_blocks, stream) != cudaSuccess ||
            tile_rows(cache.pool, size_t(prefix / qsa_pool) * qsa_index, size_t(depth / qsa_pool) * qsa_index, stream) !=
                cudaSuccess) return fail();
    }
    // Preserve the PLE look-back order if the new position moves the ring phase.
    constexpr uint32_t ple_rows = 9;
    if (prefix % ple_rows != depth % ple_rows) {
        const size_t bytes = ctx->budget.ple_bytes;
        const size_t row_bytes = bytes / ple_rows;
        auto* ple = static_cast<uint8_t*>(ctx->ple);
        if (cudaMemcpyAsync(ctx->scratch, ple, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return fail();
        for (uint32_t i = 0; i < ple_rows; ++i) {
            const size_t previous = (prefix + i) % ple_rows * row_bytes;
            const size_t next = (depth + i) % ple_rows * row_bytes;
            if (cudaMemcpyAsync(ple + next, ctx->scratch + previous, row_bytes, cudaMemcpyDeviceToDevice, stream) !=
                cudaSuccess) return fail();
        }
    }
    advance_to_synthetic_depth<<<1, 1, 0, stream>>>(ctx->dev, depth);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) return fail();
    ctx->host_position = depth;
    ctx->saved = false;
    return QW_OK;
}

extern "C" QW_API int qw_ubench_qsa_depth(int groups, float* micros) {
    if (!micros || (groups != 2048 && groups != 8192 && groups != 32768 && groups != 65536)) return QW_EINVAL;
    if (qw_check_device() != QW_OK) return QW_ECUDA;
    Storage<QvDev> dev;
    Storage<QsaScratch> scratch;
    Storage<QsaColumn> work;
    Storage<block_q8_0> key, value;
    Storage<half> pool;
    Storage<float> scores;
    const int rows = groups * qsa_pool;
    if (!dev.allocate() || !scratch.allocate() || !work.allocate() ||
        !key.allocate(rows * qsa_kv_blocks) || !value.allocate(rows * qsa_kv_blocks) ||
        !pool.allocate(groups * qsa_index) || !scores.allocate(groups)) return QW_ENOMEM;
    Stream stream;
    if (cudaStreamCreateWithFlags(&stream.value, cudaStreamNonBlocking) != cudaSuccess) return QW_ECUDA;
    const QsaCache cache{key.value, value.value, pool.value, nullptr};
    QvDev state{};
    state.position = rows - 1;
    if (cudaMemcpyAsync(dev.value, &state, sizeof(state), cudaMemcpyHostToDevice, stream.value) != cudaSuccess) return QW_ECUDA;
    fill_probe<<<(groups * qsa_index + threads - 1) / threads, threads, 0, stream.value>>>(cache, scratch.value, groups);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream.value) != cudaSuccess) return QW_ECUDA;

    const auto score = [&] {
        qw_qsa_scores(dev.value, scratch.value, cache, scores.value, groups, 1, stream.value);
        return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
    };
    const auto select = [&] {
        qw_qsa_select(dev.value, work.value, scores.value, groups, 0, 1, stream.value);
        return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
    };
    const auto attention = [&] {
        qw_qsa_attention(dev.value, scratch.value, work.value, cache, 1, stream.value);
        return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
    };
    const auto all = [&] {
        return score() == QW_OK && select() == QW_OK ? attention() : QW_ECUDA;
    };
    if (qw_time_graph(stream.value, all, micros[3], 250) != QW_OK ||
        qw_time_graph(stream.value, score, micros[0], 250) != QW_OK ||
        qw_time_graph(stream.value, select, micros[1], 250) != QW_OK ||
        qw_time_graph(stream.value, attention, micros[2], 250) != QW_OK ||
        cudaMemcpy(&state, dev.value, sizeof(state), cudaMemcpyDeviceToHost) != cudaSuccess) return QW_ECUDA;
    if (state.err != QW_OK) return state.err;
    return state.n_rows[0] == qsa_top * qsa_pool && state.contiguous[0] == 0 ? QW_OK : QW_EFAILED;
}

namespace {
// Isolated 512K probes never load weights or open a server. Keep the history
// oracle independent of qw_qsa_cache and the archive's interleaved wire order.
constexpr uint32_t depth = 524'288;
constexpr int full_groups = depth / qsa_pool;
constexpr size_t kv_bytes = size_t(depth) * 2 * qsa_layers * qsa_kv_blocks * sizeof(block_q8_0);
constexpr size_t history_bytes = kv_bytes + size_t(full_groups) * qsa_layers * qsa_index * sizeof(half);
constexpr size_t history_words = history_bytes / sizeof(uint64_t);
static_assert(history_bytes == 6'039'797'760ULL && full_groups == 131'072);

bool probe_error(cudaError_t error, const char* stage) {
    if (error == cudaSuccess) return false;
    std::fprintf(stderr, "512K probe %s: %s\n", stage, cudaGetErrorString(error));
    return true;
}

int probe_device(size_t bytes) {
    const int status = qw_check_device();
    if (status != QW_OK) return status;
    size_t free, total;
    if (probe_error(cudaMemGetInfo(&free, &total), "free memory")) return QW_ECUDA;
    return free >= bytes + QW_MIN_FREE_BYTES ? QW_OK : QW_ENOMEM;
}

__global__ void history_words_probe(uint64_t* data, unsigned* mismatch) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < history_words; i += gridDim.x * blockDim.x) {
        const uint64_t expected = (i + 1) * 0x9e3779b97f4a7c15ULL;
        if (!mismatch) data[i] = expected;
        else if (data[i] != expected) {
            atomicMin(mismatch, static_cast<unsigned>(i));
            break;
        }
    }
}
}

// Only history transfers, verification and qw_close may use this context.
extern "C" QW_API int qw_test_history_open(int save, qw_ctx** out) {
    if (!out) return QW_EINVAL;
    *out = nullptr;
    constexpr size_t bytes = history_bytes + qsa_layers * (qsa_pool - 1) * qsa_index * sizeof(half);
    const int status = probe_device(bytes);
    if (status != QW_OK) return status;
    auto* ctx = new (std::nothrow) qw_ctx{};
    if (!ctx) return QW_ENOMEM;
    ctx->config.capacity = depth;
    ctx->host_position = save ? depth : 0;
    if (probe_error(cudaStreamCreateWithFlags(&ctx->compute, cudaStreamNonBlocking), "history stream") ||
        probe_error(cudaMalloc(&ctx->arena, bytes), "history allocation")) {
        qw_close(ctx);
        return QW_ECUDA;
    }
    ctx->kv = ctx->arena;
    ctx->index = ctx->arena + kv_bytes;
    cudaError_t result;
    if (save) {
        history_words_probe<<<4096, threads, 0, ctx->compute>>>(static_cast<uint64_t*>(ctx->kv), nullptr);
        result = cudaGetLastError();
    } else {
        // Zero is never a valid complete word in the reference.
        result = cudaMemsetAsync(ctx->arena, 0, bytes, ctx->compute);
    }
    if (probe_error(result, "initialize history") ||
        probe_error(cudaStreamSynchronize(ctx->compute), "history initialization fence")) {
        qw_close(ctx);
        return QW_ECUDA;
    }
    *out = ctx;
    return QW_OK;
}

extern "C" QW_API int qw_test_history_verify(qw_ctx* ctx) {
    if (!ctx || ctx->config.capacity != depth || ctx->kv != ctx->arena || !ctx->kv) return QW_EINVAL;
    Storage<unsigned> error;
    if (!error.allocate()) return QW_ENOMEM;
    if (probe_error(cudaMemsetAsync(error.value, 0xff, sizeof(unsigned), ctx->compute), "reset comparison"))
        return QW_ECUDA;
    history_words_probe<<<4096, threads, 0, ctx->compute>>>(static_cast<uint64_t*>(ctx->kv), error.value);
    unsigned first;
    if (probe_error(cudaGetLastError(), "compare history") ||
        probe_error(cudaStreamSynchronize(ctx->compute), "comparison fence") ||
        probe_error(cudaMemcpy(&first, error.value, sizeof(first), cudaMemcpyDeviceToHost), "comparison result"))
        return QW_ECUDA;
    if (first == ~0u) return QW_OK;
    std::fprintf(stderr, "512K history: device mismatch at word %u\n", first);
    return QW_EFAILED;
}

void qw_test_fused_scores(QvDev*, const QsaScratch*, QsaCache, float*, int, int, cudaStream_t);

namespace {
constexpr int columns = 4;
static_assert(qsa_window >= columns && qsa_values == 4096 && qsa_rows == 2051);
static_assert(offsetof(QsaColumn, contiguous) == (qsa_rows + 1) * sizeof(int));

__global__ void fill_depth_oracle(QsaCache cache, QsaScratch* s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < full_groups) {
        // One negative query exercises ReLU ties. The others force winners
        // across the 16-bit boundary and at the very last complete group.
        const bool marker = i == 0 || i == 65535 || i == 65536 || i == full_groups - 1;
        // Distinguish every group from its low-16-bit alias, including markers.
        const int rank = marker ? 512 + 2 * (i >> 16) + (i & 1) : 1 + i % 251;
        cache.pool[i * qsa_index] = __int2half_rn(rank);
    }
    if (i < columns) s->index_query[i][0] = i == 0 ? -1.0f : 1.0f;
    if (i < columns * qsa_values) {
        const int col = i / qsa_values;
        const int head = (i % qsa_values) / qsa_head;
        const int lane = i % qsa_head;
        float* query = s->query_gate[col] + 2 * head * qsa_head;
        if (lane == 0) query[0] = head % 2 ? -16.0f : 16.0f;
        query[qsa_head + lane] = static_cast<float>(head % 3 - 1);
    }
    if (i >= depth * qsa_kv_blocks) return;
    const int row = i / qsa_kv_blocks;
    const int block = i % qsa_kv_blocks;
    block_q8_0 k{}, v{};
    k.d = __float2half(1.0f);
    k.qs[0] = ((row ^ (row >> 16)) + block / qsa_row_blocks) % 5 - 2;
    v.d = __float2half(1.0f / 64.0f);
    for (int lane = 0; lane < QK8_0; ++lane) {
        const int channel = block * QK8_0 + lane;
        v.qs[lane] = (13 * row + 7 * (row >> 8) + 11 * (row >> 16) + 3 * channel) % 127 - 63;
    }
    cache.k[i] = k;
    cache.v[i] = v;
}
}

// Output sizes per column are full_groups floats, qsa_rows + 2 ints, and
// qsa_values floats. The Rust test computes the expected values independently.
extern "C" QW_API int qw_test_qsa_512k(int batch, float* scores, int* rows, float* attention) {
    if (!scores || !rows || !attention) return QW_EINVAL;
    constexpr size_t score_count = columns * full_groups;
    constexpr size_t blocks = depth * qsa_kv_blocks;
    constexpr size_t pool_size = full_groups * qsa_index;
    const int status = probe_device(history_bytes / qsa_layers + score_count * sizeof(float)
        + sizeof(QvDev) + sizeof(QsaScratch) + columns * sizeof(QsaColumn));
    if (status != QW_OK) return status;
    Storage<QvDev> dev;
    Storage<QsaScratch> scratch;
    Storage<QsaColumn> work;
    Storage<block_q8_0> key, value;
    Storage<half> pool;
    Storage<float> buffer;
    if (!dev.allocate() || !scratch.allocate() || !work.allocate(columns) || !key.allocate(blocks) ||
        !value.allocate(blocks) || !pool.allocate(pool_size) || !buffer.allocate(score_count)) return QW_ENOMEM;
    QvDev state{};
    state.position = depth - columns;
    Stream stream;
    if (probe_error(cudaStreamCreateWithFlags(&stream.value, cudaStreamNonBlocking), "QSA stream")) return QW_ECUDA;
    const auto st = stream.value;
    const QsaCache cache{key.value, value.value, pool.value, nullptr};
    if (probe_error(cudaMemcpyAsync(dev.value, &state, sizeof(state), cudaMemcpyHostToDevice, st), "cursor") ||
        probe_error(cudaMemsetAsync(scratch.value, 0, sizeof(QsaScratch), st), "queries") ||
        probe_error(cudaMemsetAsync(work.value, 0xff, columns * sizeof(QsaColumn), st), "columns") ||
        probe_error(cudaMemsetAsync(pool.value, 0, pool_size * sizeof(half), st), "index") ||
        probe_error(cudaMemsetAsync(buffer.value, 0xff, score_count * sizeof(float), st), "scores")) return QW_ECUDA;
    fill_depth_oracle<<<(blocks + threads - 1) / threads, threads, 0, st>>>(cache, scratch.value);
    if (probe_error(cudaGetLastError(), "fill layer")) return QW_ECUDA;
    if (batch) qw_test_fused_scores(dev.value, scratch.value, cache, buffer.value, full_groups, columns, st);
    else qw_qsa_scores(dev.value, scratch.value, cache, buffer.value, full_groups, columns, st);
    if (probe_error(cudaGetLastError(), "score groups")) return QW_ECUDA;
    qw_qsa_select(dev.value, work.value, buffer.value, full_groups, 0, columns, st, true);
    if (probe_error(cudaGetLastError(), "select groups")) return QW_ECUDA;
    qw_qsa_attention(dev.value, scratch.value, work.value, cache, columns, st);
    constexpr size_t row_bytes = (qsa_rows + 2) * sizeof(int);
    if (probe_error(cudaGetLastError(), "attention") || probe_error(cudaStreamSynchronize(st), "QSA fence") ||
        probe_error(cudaMemcpy(&state, dev.value, sizeof(state), cudaMemcpyDeviceToHost), "read cursor"))
        return QW_ECUDA;
    if (state.err != QW_OK) return state.err;
    if (probe_error(cudaMemcpy(scores, buffer.value, score_count * sizeof(float), cudaMemcpyDeviceToHost), "read scores") ||
        probe_error(cudaMemcpy2D(rows, row_bytes, work.value, sizeof(QsaColumn), row_bytes, columns,
                                cudaMemcpyDeviceToHost), "read rows") ||
        probe_error(cudaMemcpy(attention, scratch.value->attention, columns * qsa_values * sizeof(float),
                              cudaMemcpyDeviceToHost), "read attention")) return QW_ECUDA;
    return QW_OK;
}
