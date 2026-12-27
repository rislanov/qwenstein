#include "diagnostic.cuh"
#include "moe.cuh"
#include "mmvq.h"

int qw_moe_op(qw_ctx* ctx, int op, int layer, const void* input, void* output) {
    if (!ctx || !input || !output || !ctx->published || ctx->failed ||
        layer < 0 || layer >= QW_LAYERS || ctx->budget.scratch_bytes < sizeof(MoeScratch)) return QW_EINVAL;
    auto* s = reinterpret_cast<MoeScratch*>(ctx->scratch);
    const auto stream = ctx->compute;
    if (cudaMemcpyAsync(s->mixed[0], input, sizeof(s->mixed[0]), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemsetAsync(&ctx->dev->err, 0, sizeof(ctx->dev->err), stream) != cudaSuccess) {
        cudaStreamSynchronize(stream);
        return QW_ECUDA;
    }
    const auto route = [&] {
        const int status = qw_launch_route(*ctx, &s->route, s->mixed[0], layer, 1);
        return status == QW_OK ? qw_launch_route_pack(*ctx, &s->route, s->mixed[0], 1) : status;
    };
    const auto hits = [&] { return qw_launch_hits(*ctx, &s->hit, &s->route, layer, 1); };
    const void* src = nullptr;
    size_t bytes = 0;
    int status = QW_ENOTIMPL;
    switch (op) {
        case QW_OP_MOE_ROUTE:
            status = route();
            src = s->route.columns;
            bytes = sizeof(s->route.columns[0]);
            break;
        case QW_OP_MOE_Q8K:
            status = qw_launch_route_pack(*ctx, &s->route, s->mixed[0], 1);
            src = &s->route.activation[0][0];
            bytes = sizeof(s->route.activation[0]);
            break;
        case QW_OP_MOE_HITS: {
            auto* result = static_cast<qw_moe_observation*>(output);
            status = route();
            if (status == QW_OK) status = qw_quantize_q8_1(s->mixed[0], s->input_q, moe_width, 1, stream);
            if (status == QW_OK) status = qw_launch_shared(*ctx, &s->shared, s->mixed[0], s->input_q[0], layer, 1);
            if (status == QW_OK) status = hits();
            if (status == QW_OK) status = qw_launch_merge(
                *ctx, &s->route, &s->shared, s->hit.weighted[0], nullptr, s->output[0], 1);
            if (status == QW_OK && cudaStreamSynchronize(stream) != cudaSuccess) status = QW_ECUDA;
            if (status == QW_OK) status = qw_time_graph(stream, route, result->route_us, 600);
            if (status == QW_OK) status = qw_time_graph(stream, hits, result->hit_us, 600);
            src = s->output[0];
            bytes = sizeof(s->output[0]);
            output = result->output;
            break;
        }
        case QW_OP_MOE_INDEXED_CHECK:
            return qw_check_indexed(*ctx, s, layer, *static_cast<qw_indexed_comparison*>(output));
        case QW_OP_MOE_MISS: {
            auto* result = static_cast<qw_miss_observation*>(output);
            auto* elapsed = reinterpret_cast<uint64_t*>(s->mixed[1]);
            if (cudaMemsetAsync(elapsed, 0, sizeof(*elapsed), stream) != cudaSuccess) {
                status = QW_ECUDA;
                break;
            }
            status = qw_launch_moe(*ctx, s, s->mixed[0], layer, 1, elapsed);
            const auto query = cudaStreamQuery(stream);
            if (query != cudaSuccess && query != cudaErrorNotReady) status = QW_ECUDA;
            if (status == QW_OK &&
                (cudaMemcpyAsync(&result->wait_ns, elapsed, sizeof(*elapsed), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                 cudaMemcpyAsync(&result->misses, &ctx->dev->n_miss_cur, sizeof(result->misses),
                                 cudaMemcpyDeviceToHost, stream) != cudaSuccess)) status = QW_ECUDA;
            src = s->output[0];
            bytes = sizeof(s->output[0]);
            output = result->output;
            break;
        }
    }
    uint32_t device_err = 0;
    if (status == QW_OK &&
        (cudaMemcpyAsync(output, src, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
         cudaMemcpyAsync(&device_err, &ctx->dev->err, sizeof(device_err), cudaMemcpyDeviceToHost, stream) != cudaSuccess)) {
        status = QW_ECUDA;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return QW_ECUDA;
    return status != QW_OK ? status : static_cast<int>(device_err);
}
