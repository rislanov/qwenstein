#pragma once
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

using RouteIds = std::array<int, 8>;
constexpr size_t tile_min = 256;
constexpr size_t tile_wide = 512;
constexpr size_t tile_double = 1024;
constexpr size_t tile_max = 3584;
static_assert(tile_max * RouteIds{}.size() <= 65535); // CUDA grid.y
struct Work {
    int expert;
    int first;
    int second;
    bool operator==(const Work &) const = default;
};

inline void grouped(std::span<const RouteIds> routes, std::vector<Work> & plan) {
    if (routes.empty() || routes.size() > tile_max) throw std::invalid_argument("invalid tile length");
    std::array<std::vector<int>, 256> assignments;
    for (size_t token = 0; token < routes.size(); ++token) {
        std::array<bool, 256> seen{};
        for (size_t rank = 0; rank < routes[token].size(); ++rank) {
            const int expert = routes[token][rank];
            if (expert < 0 || expert >= 256 || seen[expert]) throw std::invalid_argument("invalid router rank");
            seen[expert] = true;
            assignments[expert].push_back(int(token * 8 + rank));
        }
    }
    plan.clear();
    plan.reserve(routes.size() * 8);
    for (int expert = 0; expert < 256; ++expert) {
        const auto & list = assignments[expert];
        for (size_t index = 0; index < list.size(); index += 2) {
            plan.push_back({expert, list[index], index + 1 < list.size() ? list[index + 1] : -1});
        }
    }
}

inline std::vector<Work> grouped(std::span<const RouteIds> routes) {
    std::vector<Work> plan;
    grouped(routes, plan);
    return plan;
}
