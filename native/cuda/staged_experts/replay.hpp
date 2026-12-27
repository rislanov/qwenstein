#pragma once
#include "plan.hpp"
#include <cstddef>
#include <cstdint>
#if defined(QWG_TEST_FAULT)
#include <atomic>
#endif

constexpr int hidden = 2048;
constexpr int intermediate = 512;
constexpr int iq_words = 34;
constexpr int q5_words = 44;
constexpr int q8_words = 73;
constexpr int gate_input = 8*q8_words;
constexpr int down_input = 2*q8_words;
enum class Quant { q4 = 12, q5 = 13, q6 = 14, iq4 = 23 };
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int block_bytes(Quant quant) {
    switch (quant) {
        case Quant::q4: return 144;
        case Quant::q5: return 176;
        case Quant::q6: return 210;
        case Quant::iq4: return 136;
    }
    return 0;
}
struct Geometry {
    Quant gate, down;
    constexpr size_t gate_bytes() const { return size_t(block_bytes(gate))*8*intermediate; }
    constexpr size_t down_bytes() const { return size_t(block_bytes(down))*2*hidden; }
    constexpr size_t expert_bytes() const { return 2*gate_bytes() + down_bytes(); }
};
constexpr std::array<Geometry,3> geometries{{
    {Quant::iq4, Quant::q5},
    {Quant::q4, Quant::q5},
    {Quant::q5, Quant::q6},
}};
constexpr auto max_geometry = geometries.back();
using Weights = std::array<const uint32_t *, 3>;

#ifdef WITH_CUDA
struct Ada;
struct ResidentLayer;
Ada * open_ada(int tokens, bool staging = true);
void close_ada(Ada *) noexcept;
void set_active_tokens(Ada &, size_t tokens);
ResidentLayer * load_resident(Ada &, Geometry, const Weights &);
void close_resident(ResidentLayer *) noexcept;
constexpr size_t resident_pack_blocks = 8 * intermediate / 256;
struct ResidentPackResult {
    std::array<float, 8 * hidden> ranked;
    std::array<uint32_t, resident_pack_blocks> invalid;
};
static_assert(sizeof(ResidentPackResult) == 65600);
bool resident_project(Ada &, const ResidentLayer &, Geometry, const std::vector<Work> &,
                      const uint32_t *, ResidentPackResult &, bool inject_pack_fault);
void enable_staged_device_pack(Ada &);
bool staged_device_pack_enabled(const Ada &) noexcept;
void staged_device_pack(Ada &, Geometry, const std::vector<Work> &, const uint32_t *, float *,
                        const float *rank_weights
#if defined(QWG_TEST_FAULT)
                        , std::atomic<bool> *after_descriptor, bool inject_merge_fault
#endif
);
size_t stage_weights(Ada &, Geometry, const Weights &, const std::vector<Work> &);
void gate_up(Ada &, Geometry, const std::vector<Work> &, const uint32_t *, float *, float *, bool
#if defined(QWG_TEST_FAULT)
             , std::atomic<bool> * after_descriptor = nullptr
#endif
);
void down(Ada &, Geometry, const uint32_t *, float *, bool);
size_t device_bytes(const Ada &);
#endif

