#pragma once

#include "engine.cuh"

#include <bitset>

constexpr size_t prefill_expert_lease_bytes = 1536ULL * 1024 * 1024;
constexpr int prefill_ring_slots = 64;
constexpr int prefill_attention_rows = 4096;
constexpr int prefill_joined_rows = 2 * prefill_attention_rows;
constexpr size_t prefill_joined_lease_bytes = 2688ULL * 1024 * 1024;

constexpr int prefill_small_rows = prefill_attention_rows / 2;

inline bool qw_shared_prefill_ring(const qw_config& cfg) {
    return (cfg.flags & QW_FLAG_COMPACT) && cfg.capacity > 65'536;
}

// Use the ordinary chunk's lease even for short suffixes. Its start determines
// the logical resident mask, independent of the scratch actually overwritten.
inline size_t qw_prefill_lease(const qw_config& cfg, int chunk) {
    if (chunk > prefill_attention_rows) return prefill_joined_lease_bytes;
    if (!qw_shared_prefill_ring(cfg)) return prefill_expert_lease_bytes;
    return (chunk <= prefill_small_rows ? 768ULL : 1328ULL) * 1024 * 1024;
}

inline uint8_t* qw_prefill_expert_workspace(qw_ctx& ctx) {
    if (ctx.budget.expert_budget_bytes < ctx.prefill_lease_bytes) return nullptr;
    const size_t offset = (ctx.budget.expert_budget_bytes - ctx.prefill_lease_bytes) & ~size_t{255};
    return ctx.pool[0] + offset;
}

enum class WarmMode : int { off, observe, demand };

struct ExpertUploads;
struct WorkspaceTrace;

struct PrefillExpertLease {
    WorkspaceTrace* trace{};
    uint8_t* memory{};
    const uint8_t* written_end{};
    int32_t table[QW_LAYERS][QW_EXPERTS];
    std::bitset<24 * QW_EXPERTS> replaced_reference[3];
    uint32_t original_generation{};
    WarmMode warm{};
    size_t reference_bytes{}, restore_bytes{};
    unsigned reference_copies{}, unused_reference{}, restore_copies{};
    unsigned overlapping_slots{};
};

int qw_lease_prefill_experts(qw_ctx&, PrefillExpertLease&, size_t write_bytes);
int qw_restore_prefill_experts(qw_ctx&, PrefillExpertLease&);
int qw_copy_prefill_expert(qw_ctx&, int layer, int expert, uint8_t* target, cudaStream_t,
                           ExpertUploads* uploads = nullptr);
