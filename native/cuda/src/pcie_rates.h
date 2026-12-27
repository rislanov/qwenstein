#pragma once

#include <cstdint>
#include <optional>

namespace pcie {

// Conservative upper bound in bytes per microsecond before encoding overhead.
constexpr unsigned limit(unsigned gen, unsigned lanes) {
    constexpr unsigned per_lane[] = {0, 313, 625, 1000, 2000, 4000};
    return gen <= 5 && lanes <= 32 ? per_lane[gen] * lanes : 0;
}

// An empty result means retry. A cached zero means the link limit is unavailable.
struct LinkLimit {
    unsigned value = 0;
    bool checked = false;

    template<class Query>
    constexpr bool ready(Query query) {
        if (checked) return true;
        const auto gen = query(true);
        if (!gen) return false;
        if (*gen) {
            const auto lanes = query(false);
            if (!lanes) return false;
            value = limit(*gen, *lanes);
        }
        checked = true;
        return true;
    }
};

constexpr std::optional<uint64_t> wide_rate(uint64_t before, uint64_t after,
                                            int64_t start, int64_t end, unsigned ceiling) {
    if (start <= 0 || end <= start || end - start > 3000000 || after < before) return {};
    const auto us = uint64_t(end - start);
    const auto bytes = after - before;
    if (ceiling && bytes > us * ceiling) return {};
    const double rate = bytes * 1e6 / us;
    if (rate > 9e15) return {};
    return static_cast<uint64_t>(rate);
}

constexpr std::optional<uint64_t> narrow_rate(uint32_t before, uint32_t after,
                                              int64_t start, int64_t end, unsigned ceiling) {
    if (!ceiling || start <= 0 || end <= start) return {};
    const auto us = uint64_t(end - start);
    // Modular subtraction is unambiguous only if fewer than 2^32 bytes could pass.
    if (us < 10000 || us > UINT32_MAX / ceiling) return {};
    const uint32_t bytes = after - before;
    if (bytes > us * ceiling) return {};
    return uint64_t(bytes) * 1000000 / us;
}

constexpr std::optional<uint64_t> burst_rate(unsigned kb, int64_t us, unsigned ceiling) {
    // A descheduled NVML caller can report a long transfer as a 20 ms burst.
    if (us > 40000) return {};
    const auto bytes = uint64_t(kb) * 1024;
    if (ceiling && bytes > uint64_t(ceiling) * 1000000) return {};
    return bytes;
}

} // namespace pcie
