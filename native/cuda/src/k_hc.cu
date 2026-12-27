#include "c2.cuh"
#include "diagnostic.cuh"
#include "doorbell.cuh"
#include "gdn.cuh"
#include "mmq.h"
#include "mmvq.h"
#include "moe.cuh"
#include "qsa.cuh"

namespace {
constexpr int head_site = QW_LAYERS * 2;
constexpr int hc_norm_threads = width / 2;

// The same block representation and rounding as ggml's quantize_q8_1.
__device__ void pack_q8_1(block_q8_1* block, float value) {
    const int lane = threadIdx.x % QK8_1;
    const uint32_t magnitude = __float_as_uint(fmaxf(fabsf(value), 0.0f));
    const float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, magnitude));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(value / d);
    const int sum = warp_reduce_sum<QK8_1, true>(static_cast<int>(q));
    block->qs[lane] = q;
    if (lane == 0) block->ds = make_half2(d, d * sum);
}

template<bool pack>
__global__ void k_hc_norm(const float* residual, float* normalized, block_q8_1* packed,
                          const float* norm, int k) {
    const int col = blockIdx.y;
    const int stream = blockIdx.x;
    const int base = stream * width;
    const int offset = col * residual_width + base;
    const float* src = residual + offset;
    float* dst = normalized + offset;
    const int i = threadIdx.x;
    const int j = i + hc_norm_threads;
    const float a = col < k ? src[i] : 0.0f;
    const float b = col < k ? src[j] : 0.0f;
    __shared__ float sums[hc_norm_threads / 32];
    const float square = __fmul_rn(a, a) + __fmul_rn(b, b);
    const float mean = reduce_block<false, hc_norm_threads>(square, sums) / width;
    const float scale = 1.0f / sqrtf(mean + 1e-6f);
    const float x = (a * scale) * norm[base + i];
    const float y = (b * scale) * norm[base + j];
    dst[i] = x;
    dst[j] = y;
    if constexpr (pack) {
        pack_q8_1(packed + (offset + i) / QK8_1, x);
        pack_q8_1(packed + (offset + j) / QK8_1, y);
    }
}

__global__ void k_hc_activate_quant(const float* low, block_q8_1* packed, float* write_gate,
                                    bool head, int k) {
    const int col = blockIdx.x;
    const int i = threadIdx.x;
    // The head down matrix has 256 rows. Trunk matrices have 260.
    const float* row = low + col * (head ? hc_rank : hc_rank + streams);
    const float x = col < k ? 0.25f * row[i] : 0.0f;
    if (!head && i < streams && col < k) write_gate[col * streams + i] = 0.25f * row[hc_rank + i];
    pack_q8_1(packed + (col * hc_rank + i) / QK8_1, x * sigmoid(x));
}

__global__ void k_hc_activate(const float* low, float* activated, float* write_gate, bool head) {
    const int col = blockIdx.x;
    const int i = threadIdx.x;
    const float* row = low + col * (hc_rank + (head ? 0 : streams));
    const float value = 0.25f * row[i];
    activated[col * hc_rank + i] = value * sigmoid(value);
    if (!head && i < streams) write_gate[col * streams + i] = 0.25f * row[hc_rank + i];
}

__global__ void k_hc_mix(const float* normalized, const float* gates, float* mixed) {
    const int col = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = col * residual_width + i;
    float sum = normalized[base] * sigmoid(gates[base]);
    for (int stream = 1; stream < streams; ++stream) {
        const int off = stream * width + base;
        sum = __fadd_rn(sum, __fmul_rn(normalized[off], sigmoid(gates[off])));
    }
    mixed[col * width + i] = 0.25f * sum;
}

__global__ void k_hc_post(float* residual, const float* projected, const float* write_gate) {
    const int col = blockIdx.z;
    const int stream = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float scale = 2.0f * sigmoid(write_gate[col * streams + stream]);
    float& r = residual[col * residual_width + stream * width + i];
    r = __fadd_rn(r, __fmul_rn(projected[col * width + i], scale));
}

constexpr size_t q8_stride(int elements) { return elements / QK8_0 * sizeof(block_q8_0); }
constexpr int q8_0_type = 8;

struct Site {
    const float* norm;
    const void* down;
    const void* up;
    bool head;
};

Site weights_at(const qw_ctx& ctx, int site) {
    const bool head = site == head_site;
    const bool ffn = (site & 1) != 0;
    const int layer = head ? -1 : site / 2;
    return {
        tensor<float>(ctx, layer, head ? HeadNorm : ffn ? FfnNorm : AttnNorm),
        tensor<void>(ctx, layer, head ? HeadDown : ffn ? FfnDown : AttnDown),
        tensor<void>(ctx, layer, head ? HeadUp : ffn ? FfnUp : AttnUp),
        head,
    };
}

template<int phase = -1>
int launch(qw_ctx& ctx, C2Scratch* s, Site w, int k) {
    const int ncols = k == 1 ? 1 : window;
    const int low_width = hc_rank + (w.head ? 0 : streams);
    if constexpr (phase == -1 || phase == 0) {
        k_hc_norm<true><<<dim3(streams, ncols), hc_norm_threads, 0, ctx.compute>>>(
            s->residual[0], s->hc.normalized[0], s->hc.input_q[0], w.norm, k);
        if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    }
    if constexpr (phase == -1 || phase == 1) {
        const int status = qw_mmvq_q8(w.down, q8_stride(residual_width), s->hc.input_q,
            &s->hc.low[0][0], residual_width, low_width, ctx.suffix_decode_math ? k : ncols,
            ctx.compute, ctx.suffix_decode_math);
        if (status != QW_OK) return status;
    }
    if constexpr (phase == -1 || phase == 2) {
        k_hc_activate_quant<<<ncols, hc_rank, 0, ctx.compute>>>(
            &s->hc.low[0][0], s->hc.low_q[0], &s->write_gate[0][0], w.head, k);
        if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    }
    if constexpr (phase == -1 || phase == 3) {
        const int status = k == 1
            ? qw_mmvq_hc_up_mix(w.up, s->hc.low_q, s->hc.normalized[0], s->mixed[0], ctx.compute)
            : qw_mmvq_hc_up_mix_window(w.up, s->hc.low_q, s->hc.normalized[0], s->mixed[0], k, ctx.compute);
        if (status != QW_OK) return status;
    }
    return QW_OK;
}

int from_host(qw_ctx& ctx, void* dst, const void* src, size_t bytes) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ctx.compute) == cudaSuccess
        ? QW_OK : QW_ECUDA;
}

int to_host(qw_ctx& ctx, void* dst, const void* src, size_t bytes) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, ctx.compute) == cudaSuccess
        ? QW_OK : QW_ECUDA;
}

struct MappedToken {
    qw_token_input* host{};
    ~MappedToken() { if (host) cudaFreeHost(host); }
};

template<int phase>
int time_graph(qw_ctx& ctx, C2Scratch* s, Site w, float& elapsed_us) {
    // A cold WDDM context can start at 675 MHz. Preheat the complete site
    // before measuring phases so all sites use the same procedure.
    return qw_time_graph(ctx.compute, [&] { return launch<phase>(ctx, s, w, 1); }, elapsed_us,
                          phase == -1 ? 600 : 0);
}

int time_hc(qw_ctx& ctx, C2Scratch* s, int site, const void* in, qw_hc_timing& result) {
    if (site < 0 || site > head_site) return QW_EINVAL;
    if (from_host(ctx, s->residual[0], in, sizeof(s->residual[0])) != QW_OK ||
        cudaStreamSynchronize(ctx.compute) != cudaSuccess) return QW_ECUDA;
    const Site w = weights_at(ctx, site);
    result.phase_us[4] = 0.0f; // The scalar up projection includes mix.
    if (time_graph<-1>(ctx, s, w, result.whole_us) != QW_OK ||
        time_graph<0>(ctx, s, w, result.phase_us[0]) != QW_OK ||
        time_graph<1>(ctx, s, w, result.phase_us[1]) != QW_OK ||
        time_graph<2>(ctx, s, w, result.phase_us[2]) != QW_OK ||
        time_graph<3>(ctx, s, w, result.phase_us[3]) != QW_OK) {
        cudaStreamSynchronize(ctx.compute);
        return QW_ECUDA;
    }
    return QW_OK;
}
}

int qw_launch_hc(qw_ctx& ctx, C2Scratch* s, int site, int k) {
    if (site < 0 || site > head_site || k < 1 || k > window) return QW_EINVAL;
    return launch(ctx, s, weights_at(ctx, site), k);
}

int qw_launch_hc_post(qw_ctx& ctx, float* residual, const float* projected, const float* write_gate, int k) {
    k_hc_post<<<dim3(width / 128, streams, k), 128, 0, ctx.compute>>>(residual, projected, write_gate);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_hc_mmq(qw_ctx& ctx, int site, const float* residual, float* normalized, float* low,
                float* gates, float* mixed, float* write_gate, void* packed, int n) {
    const Site w = weights_at(ctx, site);
    const auto stream = ctx.compute;
    if (site == 0 && (ctx.config.flags & QW_FLAG_FITTED_HC0)) {
        auto* exact_pack = static_cast<block_q8_1*>(packed);
        k_hc_norm<true><<<dim3(streams, n), hc_norm_threads, 0, stream>>>(
            residual, normalized, exact_pack, w.norm, n);
        if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
        const int status = qw_mmvq_q8(w.down, q8_stride(residual_width), exact_pack, low,
                                      residual_width, hc_rank + streams, n, stream, true);
        if (status != QW_OK) return status;
        k_hc_activate_quant<<<n, hc_rank, 0, stream>>>(low, exact_pack, write_gate, false, n);
        if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
        return qw_mmvq_hc_up_mix_window(w.up, exact_pack, normalized, mixed, n, stream);
    }
    k_hc_norm<false><<<dim3(streams, n), hc_norm_threads, 0, stream>>>(residual, normalized, nullptr, w.norm, n);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    int status = qw_mmq_pack_decode_q8(normalized, packed, residual_width, n, stream);
    if (status != QW_OK) return status;
    status = qw_mmq(q8_0_type, w.down, packed, low, hc_rank + (w.head ? 0 : streams), n, residual_width, stream);
    if (status != QW_OK) return status;
    // The gate buffer can also hold the activated low-rank projection until it is packed.
    k_hc_activate<<<n, hc_rank, 0, stream>>>(low, gates, write_gate, w.head);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    status = qw_mmq_pack_decode_q8(gates, packed, hc_rank, n, stream);
    if (status != QW_OK) return status;
    status = qw_mmq(q8_0_type, w.up, packed, gates, residual_width, n, hc_rank, stream);
    if (status != QW_OK) return status;
    k_hc_mix<<<dim3(width / 128, n), 128, 0, stream>>>(normalized, gates, mixed);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int qw_op(qw_ctx* ctx, int op, int site, const void* in, void* out) {
    if (ctx && (ctx->pending_window || !qw_job_ready(*ctx))) return QW_EINVAL;
    if (op >= QW_OP_MOE_ROUTE && op <= QW_OP_MOE_MISS) return qw_moe_op(ctx, op, site, in, out);
    if (op >= QW_OP_GDN_STEP && op <= QW_OP_GDN_CHUNK_COMPARE) return qw_gdn_op(ctx, op, site, in, out);
    if (op >= QW_OP_QSA_STEP && op <= QW_OP_QSA_PREFILL_BATCH) return qw_qsa_op(ctx, op, site, in, out);
    if (!ctx || !in || !out || !ctx->dense_ready || ctx->failed ||
        ctx->budget.scratch_bytes < sizeof(C2Scratch)) return QW_EINVAL;
    auto* s = reinterpret_cast<C2Scratch*>(ctx->scratch);
    int status;
    MappedToken mapped;
    switch (op) {
        case QW_OP_HC: {
            if (site < 0 || site > head_site) return QW_EINVAL;
            auto* observation = static_cast<qw_hc_observation*>(out);
            if (from_host(*ctx, s->residual[0], in, sizeof(s->residual[0])) != QW_OK) return QW_ECUDA;
            status = qw_launch_hc(*ctx, s, site, 1);
            if (status != QW_OK) break;
            if (to_host(*ctx, observation->mixed, s->mixed[0], sizeof(s->mixed[0])) != QW_OK) {
                status = QW_ECUDA;
                break;
            }
            if (site == head_site) {
                for (float& x : observation->write_gate) x = 0.0f;
            } else {
                status = to_host(*ctx, observation->write_gate, s->write_gate[0], sizeof(s->write_gate[0]));
            }
            break;
        }
        case QW_OP_EMBED: {
            qw_token_input* device;
            if (cudaHostAlloc(&mapped.host, sizeof(*mapped.host), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&device, mapped.host, 0) != cudaSuccess) return QW_ECUDA;
            *mapped.host = *static_cast<const qw_token_input*>(in);
            status = qw_launch_embed(*ctx, s, device, 1);
            if (status == QW_OK) status = to_host(*ctx, out, s->residual[0], sizeof(s->residual[0]));
            break;
        }
        case QW_OP_PLE: {
            const auto& input = *static_cast<const qw_ple_input*>(in);
            status = from_host(*ctx, s->tokens, &input.token, sizeof(input.token));
            if (status == QW_OK) status = from_host(*ctx, s->residual[0], input.residual, sizeof(input.residual));
            if (status == QW_OK) status = qw_launch_ple(*ctx, s, 1);
            if (status == QW_OK) status = to_host(*ctx, out, s->residual[0], sizeof(s->residual[0]));
            break;
        }
        case QW_OP_HC_POST: {
            const auto& input = *static_cast<const qw_hc_post_input*>(in);
            status = from_host(*ctx, s->residual[0], input.residual, sizeof(input.residual));
            if (status == QW_OK) status = from_host(*ctx, s->mixed[0], input.output, sizeof(input.output));
            if (status == QW_OK) status = from_host(*ctx, s->write_gate[0], input.write_gate, sizeof(input.write_gate));
            if (status == QW_OK) status = qw_launch_hc_post(*ctx, s->residual[0], s->mixed[0], s->write_gate[0], 1);
            if (status == QW_OK) status = to_host(*ctx, out, s->residual[0], sizeof(s->residual[0]));
            break;
        }
        case QW_OP_HC_TIMING:
            return time_hc(*ctx, s, site, in, *static_cast<qw_hc_timing*>(out));
        case QW_OP_HEAD_INPUT:
            status = to_host(*ctx, out, s->mixed[0], sizeof(s->mixed[0]));
            break;
        case QW_OP_PREFILL_HEAD_INPUT:
            status = qw_prefill_read_head(*ctx, out);
            break;
        case QW_OP_LAYER_PROBE:
            if (!ctx->eager || ctx->state_dirty || (site != 0 && site != 1))
                return QW_EINVAL;
            if (cudaStreamSynchronize(ctx->compute) != cudaSuccess) return QW_ECUDA;
            ctx->layer_probe = site == 1 ? static_cast<float*>(out) : nullptr;
            return QW_OK;
        default:
            return QW_ENOTIMPL;
    }
    if (cudaStreamSynchronize(ctx->compute) != cudaSuccess) return QW_ECUDA;
    return status;
}
