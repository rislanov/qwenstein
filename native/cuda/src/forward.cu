#include "profile_ranges.hpp"
#include "c2.cuh"
#include "doorbell.cuh"
#include "gdn.cuh"
#include "mmvq.h"
#include "moe.cuh"
#include "phase_profile.cuh"
#include "qsa.cuh"

#include <algorithm>
#include <cuda.h>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {
constexpr int vocab = 248320;
constexpr int ple_layer = 1;
constexpr int argmax_blocks = 128;
constexpr int reduce_threads = 256;
enum class WindowHead { all, last, none };
static_assert(offsetof(C2Scratch, hc) % 16 == 0);
static_assert(sizeof(qw_token_input) % sizeof(uint32_t) == 0);

struct alignas(16) HeadScratch {
    block_q8_1 packed[width / QK8_1];
    float logits[vocab];
    uint64_t best[argmax_blocks];
};

struct alignas(16) WindowHeadScratch {
    block_q8_1 packed[QW_MAX_WINDOW][width / QK8_1];
    float logits[QW_MAX_WINDOW][vocab];
    uint64_t best[QW_MAX_WINDOW][argmax_blocks];
};

template<class Work>
Work* operator_scratch(C2Scratch* hidden) {
    return reinterpret_cast<Work*>(&hidden->hc);
}

template<bool banked>
__global__ void k_begin(QvDev* dev, const QvTokenExchange* mapped, C2Scratch* hidden) {
    const auto* input = reinterpret_cast<const uint32_t*>(&mapped->input);
    auto* row = reinterpret_cast<uint32_t*>(hidden->tokens);
    const int tid = threadIdx.x;
    for (int i = tid; i < sizeof(qw_token_input) / sizeof(uint32_t); i += blockDim.x) {
        row[i] = __ldcv(input + i);
    }
    if (tid == 0) {
        dev->err = QW_OK;
        dev->k = 1;
        dev->n_miss_cur = 0;
        dev->n_miss_token = 0;
        if constexpr (banked) dev->window_tentative = __ldcv(&mapped->tentative);
    }
}

__global__ void k_begin_window(QvDev* dev, const QvWindowExchange* mapped, C2Scratch* hidden) {
    const int col = blockIdx.x;
    const auto* input = reinterpret_cast<const uint32_t*>(&mapped->input[col]);
    auto* row = reinterpret_cast<uint32_t*>(&hidden->tokens[col]);
    for (int i = threadIdx.x; i < sizeof(qw_token_input) / sizeof(uint32_t); i += blockDim.x) {
        row[i] = __ldcv(input + i);
    }
    if (col == 0 && threadIdx.x == 0) {
        dev->err = QW_OK;
        dev->k = gridDim.x;
        dev->n_miss_cur = 0;
        dev->n_miss_token = 0;
        dev->window_tentative = __ldcv(&mapped->tentative);
    }
}

__device__ __forceinline__ uint64_t max_key(uint64_t a, uint64_t b) { return a > b ? a : b; }

__device__ uint64_t argmax_warp(uint64_t key) {
    for (int offset = 16; offset > 0; offset /= 2) {
        key = max_key(key, __shfl_down_sync(0xffffffffu, key, offset));
    }
    return key;
}

template<bool window>
__global__ void k_argmax(QvDev* dev, const float* logits, uint64_t* partial) {
    __shared__ uint64_t best[reduce_threads / 32];
    if constexpr (window) {
        logits += blockIdx.y * vocab;
        partial += blockIdx.y * argmax_blocks;
    }
    const int tid = threadIdx.x;
    uint64_t key = 0;
    for (int i = blockIdx.x * reduce_threads + tid; i < vocab; i += argmax_blocks * reduce_threads) {
        const float logit = logits[i];
        if (!isfinite(logit)) {
            atomicCAS(&dev->err, QW_OK, QW_ENONFINITE);
            continue;
        }
        const uint32_t bits = __float_as_uint(logit == 0.0f ? 0.0f : logit);
        const uint32_t ordered = (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        key = max_key(key, (static_cast<uint64_t>(ordered) << 32) | ~static_cast<uint32_t>(i));
    }
    key = argmax_warp(key);
    if ((tid % 32) == 0) best[tid / 32] = key;
    __syncthreads();
    if (tid < 32) {
        key = argmax_warp(tid < reduce_threads / 32 ? best[tid] : 0);
        if (tid == 0) partial[blockIdx.x] = key;
    }
}

__global__ void k_commit(QvDev* dev, const HeadScratch* head, QvTokenExchange* mapped, bool capture) {
    const int tid = threadIdx.x;
    uint64_t key = 0;
    if (head) {
        for (int i = tid; i < argmax_blocks; i += 32) key = max_key(key, head->best[i]);
        key = argmax_warp(key);
    }
    if (capture && dev->err == QW_OK) {
        constexpr int route_words = QW_LAYERS * QW_ROUTED / sizeof(uint32_t);
        for (int i = tid; i < route_words; i += 32) mapped->routes[i] = dev->routes[i];
        __threadfence_system();
    }
    if (tid == 0) {
        const auto error = dev->err;
        if (error == QW_OK) ++dev->position;
        mapped->output.next_token = head && error == QW_OK ? ~static_cast<uint32_t>(key) : 0;
        mapped->output.n_miss = dev->n_miss_token;
        mapped->output.err = error;
        __threadfence_system();
    }
}

__global__ void k_commit_window(QvDev* dev, const uint64_t* best, QvWindowExchange* mapped) {
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    uint64_t key = 0;
    if (best) {
        for (int i = tid; i < argmax_blocks; i += 32) key = max_key(key, best[col * argmax_blocks + i]);
        key = argmax_warp(key);
    }
    if (tid != 0) return;
    const auto error = dev->err;
    const uint32_t next = best && error == QW_OK ? ~static_cast<uint32_t>(key) : 0;
    mapped->ids[col] = next;
    if (col == gridDim.x - 1) mapped->output.next_token = next;
    if (col == 0) {
        if (error == QW_OK) dev->position += dev->k;
        mapped->output.n_miss = dev->n_miss_token;
        mapped->output.err = error;
    }
    __threadfence_system();
}

int launch_attention(qw_ctx& ctx, C2Scratch* hidden, int layer, int k = 1) {
    const float* output;
    int status;
    if (layer % qsa_pool == qsa_pool - 1) {
        auto* scratch = operator_scratch<QsaScratch>(hidden);
        status = qw_launch_qsa(ctx, scratch, hidden->mixed[0], layer, k);
        status = qw_phase(ctx, QsaPhase, status);
        output = scratch->output[0];
    } else {
        auto* scratch = operator_scratch<GdnScratch>(hidden);
        status = qw_launch_gdn(ctx, scratch, hidden->mixed[0], layer, k);
        status = qw_phase(ctx, GdnPhase, status);
        output = scratch->output[0];
    }
    if (status == QW_OK) status = qw_launch_hc_post(ctx, hidden->residual[0], output, hidden->write_gate[0], k);
    return qw_phase(ctx, MergePhase, status);
}

int launch_head(qw_ctx& ctx, C2Scratch* hidden, HeadScratch* head) {
    int status = qw_quantize_q8_1(hidden->mixed[0], head->packed, width, 1, ctx.compute);
    if (status != QW_OK) return status;
    status = qw_mmvq(GGML_TYPE_Q8_0, ctx.dense[0][Head], width / QK8_0 * sizeof(block_q8_0),
        head->packed, head->logits, width, vocab, 1, ctx.compute);
    if (status != QW_OK) return status;
    k_argmax<false><<<argmax_blocks, reduce_threads, 0, ctx.compute>>>(ctx.dev, head->logits, head->best);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

template<class Enqueue>
int launch_graph(qw_ctx& ctx, cudaGraphExec_t& exec, Enqueue enqueue) {
    if (ctx.eager) return enqueue();
    const auto stream = ctx.compute;
    if (!exec) {
        cudaGraph_t graph = nullptr;
        int status = qw_cuda_status(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        if (status != QW_OK) return status;
        status = enqueue();
        if (status == QW_OK)
            status = qw_cuda_status(cudaEventRecordWithFlags(ctx.graph_completed, stream, cudaEventRecordExternal));
        const int captured = qw_cuda_status(cudaStreamEndCapture(stream, &graph));
        if (status == QW_OK) status = captured;
        if (status == QW_OK) status = qw_cuda_status(cudaGraphInstantiate(&exec, graph, 0));
        if (graph) cudaGraphDestroy(graph);
        if (status != QW_OK) return status;
    }
    const int forced = qw_inject_allocation_error(ctx, QW_TEST_ALLOC_GRAPH);
    if (forced != QW_OK) return forced;
    qw19::Range graph_launch("graph");
    const int status = qw_cuda_status(cudaGraphLaunch(exec, stream));
    if (status != QW_OK) return status;
    const auto query = cudaStreamQuery(stream);
    return query == cudaErrorNotReady ? QW_OK : qw_cuda_status(query);
}

int wait_completion(qw_ctx& ctx, bool graph_event, bool query) {
    if (graph_event) return qw_cuda_status(cudaEventSynchronize(ctx.graph_completed));
    const int recorded = qw_cuda_status(cudaEventRecord(ctx.completed, ctx.compute));
    if (recorded != QW_OK) return recorded;
    if (query) {
        const auto ready = cudaStreamQuery(ctx.compute);
        if (ready != cudaSuccess && ready != cudaErrorNotReady) return qw_cuda_status(ready);
    }
    return qw_cuda_status(cudaEventSynchronize(ctx.completed));
}

int launch(qw_ctx& ctx, bool head) {
    return launch_graph(ctx, head ? ctx.decode_graph : ctx.ingest_graph,
                        [&] { return qw_launch_token(ctx, head); });
}

int launch_window(qw_ctx& ctx, int k, WindowHead mode) {
    auto* hidden = reinterpret_cast<C2Scratch*>(ctx.scratch);
    auto* moe = operator_scratch<MoeScratch>(hidden);
    const auto stream = ctx.compute;
    k_begin_window<<<k, reduce_threads, 0, stream>>>(ctx.dev, ctx.device_window, hidden);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    int status = qw_launch_embed(ctx, hidden, hidden->tokens, k);
    for (int layer = 0; layer < QW_LAYERS && status == QW_OK; ++layer) {
        if (layer == ple_layer) status = qw_launch_ple(ctx, hidden, k);
        if (status == QW_OK) status = qw_launch_hc(ctx, hidden, 2 * layer, k);
        if (status == QW_OK) status = launch_attention(ctx, hidden, layer, k);
        if (status == QW_OK) status = qw_launch_hc(ctx, hidden, 2 * layer + 1, k);
        if (status == QW_OK) status = qw_launch_moe(ctx, moe, hidden->mixed[0], layer, k);
        if (status == QW_OK) status = qw_launch_hc_post(
            ctx, hidden->residual[0], moe->output[0], hidden->write_gate[0], k);
    }
    if (status != QW_OK) return status;
    if (mode != WindowHead::all) {
        const uint64_t* best = nullptr;
        if (mode == WindowHead::last) {
            if (cudaMemcpyAsync(hidden->residual[0], hidden->residual[k - 1],
                sizeof(hidden->residual[0]), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return QW_ECUDA;
            status = qw_launch_hc(ctx, hidden, 2 * QW_LAYERS, 1);
            auto* head = operator_scratch<HeadScratch>(hidden);
            if (status == QW_OK) status = launch_head(ctx, hidden, head);
            if (status != QW_OK) return status;
            best = head->best;
        }
        k_commit_window<<<1, 32, 0, stream>>>(ctx.dev, best, ctx.device_window);
        return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
    }
    status = qw_launch_hc(ctx, hidden, 2 * QW_LAYERS, k);
    auto* head = operator_scratch<WindowHeadScratch>(hidden);
    if (status == QW_OK) status = qw_quantize_q8_1(hidden->mixed[0], head->packed[0], width, k, stream);
    if (status == QW_OK && k < QW_MAX_WINDOW && cudaMemsetAsync(head->packed[k], 0,
        (QW_MAX_WINDOW - k) * sizeof(head->packed[0]), stream) != cudaSuccess) status = QW_ECUDA;
    if (status == QW_OK) status = qw_mmvq_q8(ctx.dense[0][Head],
        width / QK8_0 * sizeof(block_q8_0), head->packed[0], head->logits[0], width, vocab,
        ctx.suffix_decode_math ? k : QW_MAX_WINDOW, stream, ctx.suffix_decode_math);
    if (status != QW_OK) return status;
    k_argmax<true><<<dim3(argmax_blocks, k), reduce_threads, 0, stream>>>(ctx.dev, head->logits[0], head->best[0]);
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    k_commit_window<<<k, 32, 0, stream>>>(ctx.dev, head->best[0], ctx.device_window);
    return cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA;
}

int run(qw_ctx* ctx, qw_token_input* in, qw_token_output* out, float* logits, bool head, bool tentative = false) {
    if (!ctx || !ctx->published || !ctx->job || ctx->failed || ctx->state_dirty ||
        !qw_job_ready(*ctx) ||
        in != &ctx->host_token->input || out != &ctx->host_token->output ||
        in->token >= vocab || in->position != ctx->host_position ||
        in->position >= ctx->config.capacity) return QW_EINVAL;
    qw19::Range step("step", static_cast<int>(ctx->host_position), int(head));
    if (ctx->gdn_shadow) ctx->host_token->tentative = tentative;
    ctx->state_dirty = true;
    const auto stream = ctx->compute;
    auto* profile = ctx->profile;
    if (profile) profile->recording = head && profile->active;
    int status = profile && profile->recording ? profile->start(stream) : QW_OK;
    if (status == QW_OK) status = launch(*ctx, head);
    if (status == QW_OK && logits) {
        const auto* device = operator_scratch<HeadScratch>(reinterpret_cast<C2Scratch*>(ctx->scratch));
        status = qw_cuda_status(cudaMemcpyAsync(
            logits, device->logits, sizeof(device->logits), cudaMemcpyDeviceToHost, stream));
    }
    if (status == QW_OK) status = wait_completion(*ctx, !ctx->eager && !logits, true);
    if (status == QW_OK) {
        status = out->err;
        if (status == QW_OK) {
            if (!tentative) {
                ++ctx->host_position;
                ctx->state_dirty = false;
            }
            if (profile && profile->recording && profile->finish() != QW_OK) {
                ctx->failed = true;
                status = QW_ECUDA;
            }
        }
        if (profile) profile->recording = false;
        return status;
    }
    status = qw_sync_status(stream, status);
    if (profile) profile->recording = false;
    ctx->failed = status != QW_ENOMEM;
    if (!ctx->failed) ctx->job_awaiting_done = true;
    out->err = status;
    return status;
}
}

size_t qw_executor_scratch(int capacity, int max_window) {
    const size_t qsa_bytes = sizeof(QsaScratch) +
        max_window * (sizeof(QsaColumn) + capacity / qsa_pool * sizeof(float));
    const size_t head_bytes = max_window > 1 ? sizeof(WindowHeadScratch) : sizeof(HeadScratch);
    return offsetof(C2Scratch, hc) + std::max({sizeof(C2Scratch::hc), sizeof(GdnScratch),
        qsa_bytes, sizeof(MoeScratch), head_bytes});
}

int qw_launch_token(qw_ctx& ctx, bool head) {
    auto* hidden = reinterpret_cast<C2Scratch*>(ctx.scratch);
    auto* moe = operator_scratch<MoeScratch>(hidden);
    const auto stream = ctx.compute;
    if (ctx.gdn_shadow) {
        k_begin<true><<<1, reduce_threads, 0, stream>>>(ctx.dev, ctx.device_token, hidden);
    } else {
        k_begin<false><<<1, reduce_threads, 0, stream>>>(ctx.dev, ctx.device_token, hidden);
    }
    if (cudaGetLastError() != cudaSuccess) return QW_ECUDA;
    int status = qw_launch_embed(ctx, hidden, hidden->tokens, 1);
    status = qw_phase(ctx, EmbedPhase, status);
    for (int layer = 0; layer < QW_LAYERS && status == QW_OK; ++layer) {
        if (layer == ple_layer) status = qw_phase(ctx, PlePhase, qw_launch_ple(ctx, hidden, 1));
        if (status == QW_OK) status = qw_launch_hc(ctx, hidden, 2 * layer, 1);
        if (status == QW_OK) status = qw_probe_layer(ctx, layer, LayerProbe::AttentionInput, hidden->mixed[0]);
        status = qw_phase(ctx, HcPhase, status);
        if (status == QW_OK) status = launch_attention(ctx, hidden, layer);
        if (status == QW_OK) status = qw_launch_hc(ctx, hidden, 2 * layer + 1, 1);
        if (status == QW_OK) status = qw_probe_layer(ctx, layer, LayerProbe::ExpertInput, hidden->mixed[0]);
        status = qw_phase(ctx, HcPhase, status);
        if (status == QW_OK) status = qw_launch_moe(ctx, moe, hidden->mixed[0], layer, 1);
        if (status == QW_OK) status = qw_launch_hc_post(
            ctx, hidden->residual[0], moe->output[0], hidden->write_gate[0], 1);
        if (status == QW_OK) status = qw_probe_layer(ctx, layer, LayerProbe::Residual, hidden->residual[0]);
        status = qw_phase(ctx, MergePhase, status);
    }
    auto* scores = head ? operator_scratch<HeadScratch>(hidden) : nullptr;
    if (status == QW_OK && head) status = qw_phase(ctx, HcPhase,
        qw_launch_hc(ctx, hidden, 2 * QW_LAYERS, 1));
    if (status == QW_OK && head) status = launch_head(ctx, hidden, scores);
    if (status != QW_OK) return status;
    k_commit<<<1, 32, 0, stream>>>(ctx.dev, scores, ctx.device_token, ctx.capture_routes);
    return qw_phase(ctx, HeadPhase, cudaGetLastError() == cudaSuccess ? QW_OK : QW_ECUDA);
}

int qw_token_io(qw_ctx* ctx, qw_token_input** input, qw_token_output** output) {
    if (!ctx || !input || !output || ctx->failed) return QW_EINVAL;
    *input = &ctx->host_token->input;
    *output = &ctx->host_token->output;
    return QW_OK;
}

int qw_set_route_capture(qw_ctx* ctx, int enable, const uint8_t** receipt) {
    if (!ctx || ctx->failed || ctx->state_dirty || !receipt || (enable != 0 && enable != 1)) return QW_EINVAL;
    const bool capture = enable != 0;
    if (capture != ctx->capture_routes) {
        if (cudaStreamSynchronize(ctx->compute) != cudaSuccess) return QW_ECUDA;
        const int status = qw_release_graphs(*ctx);
        if (status != QW_OK) return status;
        ctx->capture_routes = capture;
    }
    *receipt = capture ? reinterpret_cast<const uint8_t*>(ctx->host_token->routes) : nullptr;
    return QW_OK;
}

int qw_set_eager(qw_ctx* ctx, int eager) {
    if (!ctx || ctx->failed || ctx->pending_window || (eager != 0 && eager != 1)) return QW_EINVAL;
    if (!eager && (ctx->layer_probe || (ctx->profile && ctx->profile->active))) return QW_EINVAL;
    ctx->eager = eager != 0;
    return QW_OK;
}

int qw_profiler(int start) {
    if (start != 0 && start != 1) return QW_EINVAL;
    using Profile = CUresult(CUDAAPI*)();
    const auto driver = GetModuleHandleW(L"nvcuda.dll");
    if (!driver) return QW_ECUDA;
    const auto call = reinterpret_cast<Profile>(GetProcAddress(driver, start ? "cuProfilerStart" : "cuProfilerStop"));
    return call && call() == CUDA_SUCCESS ? QW_OK : QW_ECUDA;
}

int qw_decode(qw_ctx* ctx, qw_token_input* input, qw_token_output* output, float* logits) {
    return run(ctx, input, output, logits, true);
}

int qw_ingest(qw_ctx* ctx, qw_token_input* input, qw_token_output* output) {
    return run(ctx, input, output, nullptr, false);
}

namespace {
bool valid_window(qw_ctx* ctx, const qw_token_input* rows, int k, const qw_token_output* output,
                  bool prefill = false) {
    if (!ctx || !rows || !output || !ctx->published || !ctx->job || ctx->failed ||
        ctx->state_dirty || ctx->pending_window || !qw_job_ready(*ctx) ||
        ctx->layer_probe || ctx->capture_routes || (ctx->adapt && !prefill) ||
        (ctx->profile && ctx->profile->active) || k < 2 || k > static_cast<int>(ctx->config.max_window) ||
        static_cast<uint32_t>(k) > ctx->config.capacity - ctx->host_position) return false;
    for (int i = 0; i < k; ++i) {
        if (rows[i].position != ctx->host_position + i || rows[i].token >= vocab) return false;
    }
    return true;
}

int run_window(qw_ctx* ctx, const qw_token_input* rows, int k, uint32_t* ids,
               qw_token_output* output, float* logits, bool tentative, WindowHead mode = WindowHead::all) {
    qw19::Range window("window", static_cast<int>(ctx->host_position), k);
    auto* mapped = ctx->host_window;
    if (rows != mapped->input) std::copy_n(rows, k, mapped->input);
    mapped->tentative = tentative;
    ctx->state_dirty = true;
    const auto stream = ctx->compute;
    auto* graphs = ctx->window_graphs;
    if (mode == WindowHead::last) graphs = ctx->suffix_head_graphs;
    if (mode == WindowHead::none) graphs = ctx->suffix_ingest_graphs;
    int status = launch_graph(*ctx, graphs[k - 2], [&] {
        ctx->suffix_decode_math = mode != WindowHead::all;
        const int launched = launch_window(*ctx, k, mode);
        ctx->suffix_decode_math = false;
        return launched;
    });
    if (status == QW_OK && logits) {
        auto* hidden = reinterpret_cast<C2Scratch*>(ctx->scratch);
        const bool all = mode == WindowHead::all;
        const float* device = all ? operator_scratch<WindowHeadScratch>(hidden)->logits[0]
                                  : operator_scratch<HeadScratch>(hidden)->logits;
        status = qw_cuda_status(cudaMemcpyAsync(
            logits, device, (all ? k : 1) * vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (status == QW_OK) status = qw_inject_allocation_error(*ctx, QW_TEST_ALLOC_WINDOW_EVENT);
    if (status == QW_OK) status = wait_completion(*ctx, !ctx->eager && !logits, false);
    if (status == QW_OK) {
        *output = mapped->output;
        if (output->err != QW_OK) {
            // Restoring GPU state does not retire a CPU job that missed its deadline.
            if (output->err == QW_ETIMEOUT) ctx->job_awaiting_done = true;
            return output->err;
        }
        if (ids) std::copy_n(mapped->ids, k, ids);
        if (!tentative) {
            ctx->host_position += k;
            ctx->state_dirty = false;
        }
        return QW_OK;
    }
    status = qw_sync_status(stream, status);
    ctx->failed = status != QW_ENOMEM;
    if (!ctx->failed) ctx->job_awaiting_done = true;
    *output = {};
    output->err = status;
    return status;
}

int restore_window(qw_ctx& ctx) {
    if (qw_restore_state(ctx, ctx.window_checkpoint, true) != QW_OK) {
        ctx.failed = true;
        return QW_ECUDA;
    }
    ctx.state_dirty = false;
    return QW_OK;
}

int rollback_failed_window(qw_ctx& ctx, int failure) {
    if (ctx.failed) return failure;
    // Restoring GPU state does not retire a CPU producer that missed the deadline.
    ctx.job_awaiting_done = true;
    const int restore = restore_window(ctx);
    return restore == QW_OK ? failure : restore;
}
}

int qw_window_logits(qw_ctx* ctx, const qw_token_input* rows, int k, uint32_t* ids,
                      qw_token_output* output, float* logits) {
    if (!ids || !valid_window(ctx, rows, k, output)) return QW_EINVAL;
    return run_window(ctx, rows, k, ids, output, logits, false);
}

int qw_window(qw_ctx* ctx, const qw_token_input* rows, int k, uint32_t* ids, qw_token_output* output) {
    return qw_window_logits(ctx, rows, k, ids, output, nullptr);
}

int qw_window_prefill(qw_ctx* ctx, const qw_token_input* rows, int k, int head,
                      qw_token_output* output, float* logits) {
    if ((head != 0 && head != 1) || (!head && logits) || !valid_window(ctx, rows, k, output, true))
        return QW_EINVAL;
    return run_window(ctx, rows, k, nullptr, output, logits, false,
                      head ? WindowHead::last : WindowHead::none);
}

int qw_window_begin(qw_ctx* ctx, const qw_token_input* rows, int k, uint32_t* ids,
                     qw_token_output* output, float* logits) {
    if (!ids || !valid_window(ctx, rows, k, output) || !ctx->window_checkpoint) return QW_EINVAL;
    const int saved = qw_checkpoint_state(*ctx, QW_CHECKPOINT_SAVE, ctx->window_checkpoint, true);
    if (saved != QW_OK) {
        const int fenced = qw_sync_status(ctx->compute, saved);
        ctx->failed = fenced != QW_ENOMEM;
        return fenced;
    }
    const int status = run_window(ctx, rows, k, ids, output, logits, true);
    if (status != QW_OK) return rollback_failed_window(*ctx, status);
    ctx->pending_window = k;
    return QW_OK;
}

int qw_window_accept(qw_ctx* ctx, int accepted, qw_token_output* output) {
    if (!ctx || !output || ctx->failed || !ctx->pending_window || accepted < 0 ||
        static_cast<uint32_t>(accepted) > ctx->pending_window) return QW_EINVAL;
    const int proposed = static_cast<int>(ctx->pending_window);
    ctx->pending_window = 0;
    if (accepted == proposed) {
        *output = ctx->host_window->output;
    } else {
        int status = restore_window(*ctx);
        if (status != QW_OK) return status;
        if (accepted == 0) {
            *output = {};
            return QW_OK;
        }
        // Replay into the shadow as well so a failed acceptance can be retried.
        if (accepted == 1) {
            auto* single = ctx->host_token;
            single->input = ctx->host_window->input[0];
            status = run(ctx, &single->input, &single->output, nullptr, true, true);
            if (status == QW_OK) *output = single->output;
        } else {
            uint32_t replay_ids[QW_MAX_WINDOW];
            status = run_window(ctx, ctx->host_window->input, accepted, replay_ids, output, nullptr, true);
        }
        if (status != QW_OK) return rollback_failed_window(*ctx, status);
    }
    const int status = qw_accept_gdn_shadow(*ctx);
    if (status != QW_OK) return rollback_failed_window(*ctx, status);
    ctx->host_position += accepted;
    ctx->state_dirty = false;
    return QW_OK;
}
