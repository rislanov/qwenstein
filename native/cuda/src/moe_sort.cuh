#pragma once

#include "engine.cuh"

constexpr int moe_cpu_rows = 8;

enum MoePrefillClass : uint8_t { MoeResident, MoeCpu, MoeStream };

struct MoePrefillOrder {
    int32_t* counts;
    int32_t* offsets;
    int32_t* cursors;
    int32_t* sorted_rows;
    int32_t* rank_to_sorted;
    MoePrefillClass* classes;
};

// Offsets delimit expert groups in sorted_rows. Every (row, rank) has a
// reverse index, so reduction can preserve the routing order.
int qw_prefill_cpu_threshold(const qw_ctx&, int rows);
int qw_sort_prefill_routes(qw_ctx&, const qw_route_observation*, const int32_t* slots,
                            int rows, MoePrefillOrder, int cpu_threshold);
