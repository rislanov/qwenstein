#pragma once

#include "engine.cuh"

#include <bitset>

constexpr size_t prefill_expert_lease_bytes = 1536ULL * 1024 * 1024;
constexpr int prefill_ring_slots = 64;
constexpr int prefill_attention_rows = 4096;
constexpr int prefill_joined_rows = 2 * prefill_attention_rows;
constexpr size_t prefill_joined_lease_bytes = 2688ULL * 1024 * 1024;

inline uint8_t* qw_prefill_expert_workspace(qw_ctx& ctx) {
    if (ctx.budget.expert_budget_bytes < ctx.prefill_lease_bytes) return nullptr;
    const size_t offset = (ctx.budget.expert_budget_bytes - ctx.prefill_lease_bytes) & ~size_t{255};
    return ctx.pool[0] + offset;
}

enum class WarmMode : int { off, observe, demand };

struct PrefillExpertLease {
    uint8_t* memory{};
    const uint8_t* written_end{};
    int32_t table[QW_LAYERS][QW_EXPERTS];
    std::bitset<24 * QW_EXPERTS> replaced_reference[3];
    uint32_t original_generation{};
    WarmMode warm{};
    size_t reference_bytes{}, restore_bytes{};
    unsigned reference_copies{}, unused_reference{}, restore_copies{};
};

int qw_lease_prefill_experts(qw_ctx&, PrefillExpertLease&, size_t write_bytes);
int qw_restore_prefill_experts(qw_ctx&, PrefillExpertLease&);
int qw_copy_prefill_expert(qw_ctx&, int layer, int expert, uint8_t* target, cudaStream_t);
