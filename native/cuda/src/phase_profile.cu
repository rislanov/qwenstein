#include "phase_profile.cuh"

#include <algorithm>
#include <memory>
#include <new>

int qw_profile_enable(qw_ctx* ctx, int enable) {
    if (!ctx || ctx->failed || ctx->pending_window || (enable != 0 && enable != 1) || (enable && !ctx->eager)) {
        return QW_EINVAL;
    }
    if (enable && !ctx->profile) {
        auto profile = std::unique_ptr<QvProfile>(new (std::nothrow) QvProfile);
        if (!profile) return QW_ENOMEM;
        if (!profile->init()) return QW_ECUDA;
        ctx->profile = profile.release();
    }
    if (ctx->profile) ctx->profile->active = enable != 0;
    return QW_OK;
}

int qw_profile_read(qw_ctx* ctx, double* phases, int count, int* tokens) {
    if (!ctx || !ctx->profile || ctx->profile->active || ctx->failed ||
        !phases || !tokens || count != PhaseCount) return QW_EINVAL;
    auto& profile = *ctx->profile;
    *tokens = profile.tokens;
    for (int i = 0; i < PhaseCount; ++i) {
        phases[i] = profile.tokens ? profile.totals[i] / profile.tokens : 0.0;
    }
    std::fill(std::begin(profile.totals), std::end(profile.totals), 0.0);
    profile.tokens = 0;
    return QW_OK;
}
