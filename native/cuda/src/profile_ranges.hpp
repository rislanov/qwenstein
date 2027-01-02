#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if __has_include(<nvtx3/nvToolsExt.h>)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <nvtx3/nvToolsExt.h>
#elif defined(QW19_REQUIRE_NVTX)
#error "Add NVTX c/include to the compiler include path"
#endif

// Host submission ranges only. Never put an event or a fence into a graph.
// The small CUDA redistributable used for release builds may omit NVTX.
namespace qw19 {
inline bool enabled() {
    static const bool on = [] {
        const auto* flag = std::getenv("QWENSTEIN_ENGINE_PROFILE_NVTX");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return on;
}

inline bool available() {
#if __has_include(<nvtx3/nvToolsExt.h>)
    return true;
#else
    if (enabled()) std::fprintf(stderr, "Profile requires NVTX3 headers at build time\n");
    return !enabled();
#endif
}

class Range {
    bool active = false;

public:
    explicit Range(const char* name, int x = -1, int y = -1) {
#if __has_include(<nvtx3/nvToolsExt.h>)
        if (!enabled()) return;
        char text[96];
        std::snprintf(text, sizeof(text), "qw19/%s/%d/%d", name, x, y);
        nvtxRangePushA(text);
        active = true;
#endif
    }
    Range(const Range&) = delete;
    void close() {
#if __has_include(<nvtx3/nvToolsExt.h>)
        if (active) nvtxRangePop();
        active = false;
#endif
    }
    ~Range() { close(); }
};
}  // namespace qw19
