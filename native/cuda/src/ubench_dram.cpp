#define NOMINMAX
#include "qw.h"

#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <latch>
#include <map>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t bytes = 64ULL << 20;
constexpr size_t words = bytes / sizeof(uint64_t);
constexpr int passes = 16;
constexpr size_t cores = 14;

// One group per inference process. Logical IDs are relative to this group.
struct Topology {
    uint16_t group{};
    uint64_t allowed{};
    uint8_t core[64]{}, efficiency[64]{};
};

bool topology(Topology& result) {
    const auto process = GetCurrentProcess();
    GROUP_AFFINITY current{};
    DWORD_PTR allowed, system;
    if (!GetThreadGroupAffinity(GetCurrentThread(), &current) ||
        !GetProcessAffinityMask(process, &allowed, &system)) return false;
    result.group = current.Group;

    ULONG count = 0;
    if (!GetProcessDefaultCpuSets(process, nullptr, 0, &count) &&
        GetLastError() != ERROR_INSUFFICIENT_BUFFER) return false;
    std::vector<ULONG> defaults(count);
    if (count && !GetProcessDefaultCpuSets(process, defaults.data(), count, &count)) return false;
    defaults.resize(count);

    ULONG size = 0;
    GetSystemCpuSetInformation(nullptr, 0, &size, process, 0);
    if (!size) return false;
    std::vector<BYTE> buffer(size);
    if (!GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()),
                                    size, &size, process, 0)) return false;
    for (size_t offset = 0; offset < size;) {
        const auto& info = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
        if (!info.Size || info.Size > size - offset) return false;
        offset += info.Size;
        if (info.Type != CpuSetInformation || info.CpuSet.Group != current.Group) continue;
        const auto& cpu = info.CpuSet;
        const unsigned id = cpu.LogicalProcessorIndex;
        if (id >= 64 || !(allowed & (uint64_t{1} << id))) continue;
        if (cpu.Allocated && !cpu.AllocatedToTargetProcess) continue;
        if (!defaults.empty() && std::find(defaults.begin(), defaults.end(), cpu.Id) == defaults.end()) continue;
        result.allowed |= uint64_t{1} << id;
        result.core[id] = cpu.CoreIndex;
        result.efficiency[id] = cpu.EfficiencyClass;
    }
    return true;
}

// The DDR and row microbenchmarks measure fixed reference configurations.
bool core_ids(std::array<unsigned, cores>& ids, size_t efficiency_cores) {
    Topology cpu;
    if (!topology(cpu)) return false;
    std::map<unsigned, std::map<unsigned, unsigned>> classes;
    for (unsigned id = 0; id < 64; ++id) {
        if (cpu.allowed & (uint64_t{1} << id)) classes[cpu.efficiency[id]].try_emplace(cpu.core[id], id);
    }
    if (classes.size() < 2 || classes.rbegin()->second.size() < 6 ||
        classes.begin()->second.size() < efficiency_cores) return false;
    auto p = classes.rbegin()->second.begin();
    auto e = classes.begin()->second.begin();
    for (size_t i = 0; i < 6 + efficiency_cores; ++i) {
        ids[i] = i < 6 ? (p++)->second : (e++)->second;
        if (ids[i] >= 8 * sizeof(DWORD_PTR)) return false;
    }
    return true;
}

// Same four-accumulator AVX2 scan and 64 MiB per worker as the Phase 0 floor.
__declspec(noinline) uint64_t scan(const uint64_t* data) {
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (size_t i = 0; i < words; i += 16) {
        a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i)));
        b = _mm256_xor_si256(b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 4)));
        c = _mm256_xor_si256(c, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 8)));
        d = _mm256_xor_si256(d, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 12)));
    }
    alignas(32) uint64_t value[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(value), _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d)));
    return value[0] ^ value[1] ^ value[2] ^ value[3];
}

struct Region {
    uint64_t* data{};
    ~Region() { if (data) VirtualFree(data, 0, MEM_RELEASE); }
};

struct alignas(64) Observation {
    Clock::time_point start, finish;
    uint64_t expected;
    volatile uint64_t observed;
    unsigned cpu_start, cpu_finish;
    bool pinned;
};

int measure_dram(int e_cores, const std::array<const uint64_t*, cores>& data,
                 const std::array<uint64_t, cores>& expected, double* gb_s, bool runtime_priority = false) {
    const int n = 6 + e_cores;
    std::array<unsigned, cores> ids{};
    if (!core_ids(ids, e_cores)) return QW_ENOTIMPL;
    for (int trial = 0; trial < 3; ++trial) {
        std::array<Observation, cores> result{};
        std::latch ready(n), go(1);
        bool cancel = false;
        std::vector<std::jthread> workers;
        workers.reserve(n);
        try {
            for (int i = 0; i < n; ++i) workers.emplace_back([&, i] {
                auto& item = result[i];
                item.pinned = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << ids[i]) != 0;
                if (runtime_priority) {
                    item.pinned &= SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) != 0;
                }
                item.expected = scan(data[i]);
                ready.count_down();
                go.wait();
                if (cancel) return;
                item.cpu_start = GetCurrentProcessorNumber();
                item.start = Clock::now();
                for (int lap = 0; lap < passes; ++lap) item.observed = item.observed + scan(data[i]);
                item.finish = Clock::now();
                item.cpu_finish = GetCurrentProcessorNumber();
            });
        } catch (...) {
            cancel = true;
            go.count_down();
            return QW_EFAILED;
        }
        ready.wait();
        go.count_down();
        for (auto& thread : workers) thread.join();
        auto first = result[0].start, last = result[0].finish;
        for (int i = 0; i < n; ++i) {
            const auto& item = result[i];
            if (!item.pinned || item.cpu_start != ids[i] || item.cpu_finish != ids[i] ||
                item.expected != expected[i] || item.observed != passes * expected[i]) return QW_EFAILED;
            first = std::min(first, item.start);
            last = std::max(last, item.finish);
        }
        gb_s[trial] = (bytes * n * passes) / std::chrono::duration<double, std::nano>(last - first).count();
    }
    return QW_OK;
}

int dram(int e_cores, double* gb_s, uint32_t* os_error) {
    const int n = 6 + e_cores;
    std::array<Region, cores> memory;
    std::array<const uint64_t*, cores> data{};
    std::array<uint64_t, cores> expected{};
    for (int i = 0; i < n; ++i) {
        auto& region = memory[i];
        region.data = static_cast<uint64_t*>(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!region.data) {
            *os_error = GetLastError();
            return QW_ENOMEM;
        }
        uint64_t prng = i + 271;
        for (size_t j = 0; j < words; ++j) {
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            region.data[j] = prng;
            expected[i] ^= prng;
        }
        data[i] = region.data;
    }
    return measure_dram(e_cores, data, expected, gb_s);
}
}

extern "C" QW_API int qw_ubench_dram(int e_cores, int page_mode, double* gb_s, uint32_t* os_error) {
    if (!gb_s || !os_error || (e_cores != 2 && e_cores != 4 && e_cores != 8) ||
        (page_mode != 0 && page_mode != 1)) return QW_EINVAL;
    *os_error = 0;
    if (page_mode != 0) return QW_ENOTIMPL;
    try { return dram(e_cores, gb_s, os_error); }
    catch (...) { return QW_EFAILED; }
}

extern "C" QW_API int qw_ubench_pin_p(int index) {
    if (index < 0 || index >= 6) return QW_EINVAL;
    try {
        std::array<unsigned, cores> ids{};
        if (!core_ids(ids, 0)) return QW_ENOTIMPL;
        return SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << ids[index]) ? QW_OK : QW_EFAILED;
    } catch (...) { return QW_EFAILED; }
}

extern "C" QW_API int qw_cpu_topology(uint16_t* group, uint64_t* allowed, uint8_t* core, uint8_t* efficiency) {
    if (!group || !allowed || !core || !efficiency) return QW_EINVAL;
    try {
        Topology cpu;
        if (!topology(cpu)) return QW_EFAILED;
        *group = cpu.group;
        *allowed = cpu.allowed;
        std::copy_n(cpu.core, 64, core);
        std::copy_n(cpu.efficiency, 64, efficiency);
        return QW_OK;
    } catch (...) { return QW_EFAILED; }
}

extern "C" QW_API int qw_pin_cpu(uint16_t group, uint8_t id, uintptr_t* previous) {
    if (id >= 64) return QW_EINVAL;
    const auto thread = GetCurrentThread();
    GROUP_AFFINITY current{};
    if (!GetThreadGroupAffinity(thread, &current) || current.Group != group) return QW_EFAILED;
    const auto old = SetThreadAffinityMask(thread, DWORD_PTR{1} << id);
    if (!old) return QW_EFAILED;
    if (previous) *previous = old;
    return QW_OK;
}

extern "C" QW_API void qw_restore_host(uintptr_t previous) {
    if (previous) SetThreadAffinityMask(GetCurrentThread(), previous);
}

extern "C" QW_API int qw_ubench_arena_dram(const void* host, size_t size, double* gb_s) {
    if (!host || size < 6 * bytes || !gb_s) return QW_EINVAL;
    try {
        std::array<const uint64_t*, cores> data{};
        std::array<uint64_t, cores> expected{};
        const auto* base = static_cast<const uint64_t*>(host);
        for (size_t i = 0; i < 6; ++i) {
            data[i] = base + i * words;
            expected[i] = scan(data[i]);
        }
        return measure_dram(0, data, expected, gb_s, true);
    } catch (...) { return QW_EFAILED; }
}
