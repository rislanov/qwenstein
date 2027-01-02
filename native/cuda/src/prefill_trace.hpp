#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>

// Count successful expert H2D submissions, including a plane split at a
// registration boundary. Table, activation and metadata copies are excluded.
struct ExpertUploads {
    unsigned calls{};
    size_t bytes{};

    void submitted(size_t n) {
        ++calls;
        bytes += n;
    }
};

struct WorkspaceTrace {
    ExpertUploads reference, streamed, restore;
    // Bits per physical slot: occupied at entry, replaced reference, restored,
    // restore crossed a registration boundary. Never emit addresses or tokens.
    unsigned char flags[3][6144]{};

    void emit(unsigned start, unsigned capacity, unsigned generation, int warm, bool shared,
              size_t ring, size_t arena, size_t io, size_t qsa, const uint32_t* slots) const {
        std::fprintf(stderr, "QW60V1 layout %u %u %u %d %d %zu %zu %zu %zu %u %zu %u %zu %u %zu\n",
                     start, capacity, generation, warm, int(shared), ring, arena, io, qsa,
                     reference.calls, reference.bytes, streamed.calls, streamed.bytes,
                     restore.calls, restore.bytes);
        for (int pool = 0; pool < 3; ++pool) {
            char map[6145];
            for (unsigned i = 0; i < slots[pool]; ++i) map[i] = "0123456789abcdef"[flags[pool][i]];
            map[slots[pool]] = 0;
            std::fprintf(stderr, "QW60V1 slots %u %d %s\n", start, pool, slots[pool] ? map : "-");
        }
        std::fflush(stderr);
    }
};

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
    WorkspaceTrace workspace;

    void reset() {
        workspace = {};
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
