#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>

// Host-only diagnostics. A row describes one layer of a successful batch.
// Actions are indexed by expert ID: prefetch, demand copy, ring hit or none.
struct PrefillTrace {
    struct Layer {
        int nt;
        int32_t counts[256];
        char classes[257];
        char actions[257];
    };
    Layer layers[40];

    void reset() {
        for (auto& layer : layers) {
            std::memset(layer.actions, '-', 256);
            layer.actions[256] = '\0';
        }
    }

    void emit(unsigned start, int rows, int layout, size_t lease, size_t written,
              uint64_t budget, const uint32_t* slots, size_t reference, size_t restore,
              unsigned references, unsigned restores, unsigned overlapping) const {
        std::fprintf(stderr, "QWPF1 batch %u %d %d %zu %zu %llu %u %u %u %zu %zu %u %u %u\n",
                     start, rows, layout, lease, written, static_cast<unsigned long long>(budget),
                     slots[0], slots[1], slots[2], reference, restore, references, restores, overlapping);
        for (int i = 0; i < 40; ++i) {
            const auto& layer = layers[i];
            // Emit one line at a time so another stderr writer cannot split a row.
            char line[4096];
            int used = std::snprintf(line, sizeof(line), "QWPF1 layer %d %d %s %s",
                                     i, layer.nt, layer.classes, layer.actions);
            for (int count : layer.counts) {
                if (used < 0 || size_t(used) >= sizeof(line)) return;
                const int n = std::snprintf(line + used, sizeof(line) - used, " %d", count);
                if (n < 0) return;
                used += n;
            }
            if (size_t(used) >= sizeof(line)) return;
            line[used++] = '\n';
            std::fwrite(line, 1, used, stderr);
        }
        std::fflush(stderr);
    }
};
