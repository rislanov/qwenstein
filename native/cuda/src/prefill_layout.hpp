#pragma once

#include <cstddef>

// Host-only offsets. The caller supplies MMQ sizes and physical ring strides.
// QSA may borrow [0, ring_begin) before routing. Residual and I/O follow arena.
struct PrefillLayout {
    size_t mixed, write_gate, router, routes;
    size_t counts, offsets, cursors, sorted_rows, rank_to_sorted, classes;
    size_t ring_slots, bank_offsets, bank_rows;
    size_t up, down, bank_down, correction, low_packed, packed, tiles;
    size_t shared_down, shared_scale, job_spec, ring_begin, bank[3]{}, arena{};

    constexpr PrefillLayout(size_t rows, size_t packed_bytes, size_t tile_bytes, const size_t strides[3],
                            bool shared, bool reserve_low) {
        auto take = [&](size_t bytes) {
            const size_t offset = arena;
            arena += (bytes + 255) & ~size_t{255};
            return offset;
        };
        const size_t pairs = rows * 8;
        mixed = take(rows * 2048 * sizeof(float));
        write_gate = take(rows * 4 * sizeof(float));
        router = take(rows * 256 * sizeof(float));
        routes = take(rows * 104);
        counts = take(256 * 4);
        offsets = take(257 * 4);
        cursors = take(256 * 4);
        sorted_rows = take(pairs * 4);
        rank_to_sorted = take(pairs * 4);
        classes = take(256);
        ring_slots = take(256 * 4);
        bank_offsets = take(257 * 4);
        bank_rows = take(pairs * 4);
        up = take(pairs * 512 * sizeof(float));
        down = take(pairs * 2048 * sizeof(float));
        bank_down = take(pairs * 2048 * sizeof(float));
        correction = take(pairs * 2048 * sizeof(float));
        low_packed = take(reserve_low ? rows * 2048 * sizeof(float) : 0);
        packed = take(packed_bytes);
        tiles = take(tile_bytes);
        shared_down = take(rows * 2048 * sizeof(float));
        shared_scale = take(rows * sizeof(float));
        job_spec = take(2572);
        ring_begin = arena;
        for (int i = 0; i < (shared ? 1 : 3); ++i) bank[i] = take(64 * strides[shared ? 2 : i]);
    }
};
