#include "qsa.cuh"
#include "diagnostic.cuh"
#include "doorbell.cuh"

#include <algorithm>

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
    if (qw_prepare_primary(nullptr) != QW_OK) return QW_ECUDA;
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
