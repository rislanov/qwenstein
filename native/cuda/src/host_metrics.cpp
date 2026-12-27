// In Live mode, read the selected PCI address once and return the two model names.
// Each subsequent byte requests one counters line. No CUDA context or GPU work.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <nvml.h>
#include <intrin.h>
#include <cstring>
#include <cmath>
#include <chrono>
#include "pcie_rates.h"
#include <cwchar>
#include <cstdio>
#include <cstdint>
#include <optional>

using Reading = std::optional<uint64_t>;

static Reading formatted(PDH_HCOUNTER counter, DWORD format = PDH_FMT_DOUBLE) {
    PDH_FMT_COUNTERVALUE result{};
    if (!counter || PdhGetFormattedCounterValue(counter, format,
            nullptr, &result) != ERROR_SUCCESS ||
        (result.CStatus != PDH_CSTATUS_VALID_DATA && result.CStatus != PDH_CSTATUS_NEW_DATA) ||
        !std::isfinite(result.doubleValue) || result.doubleValue < 0 || result.doubleValue > 9e15)
        return {};
    return static_cast<uint64_t>(result.doubleValue + 0.5);
}

struct Traffic {
    Reading rx, tx;
    bool short_sample = false;
};

struct Pcie {
    nvmlFieldValue_t previous[2]{};
    bool fallback = false;

    // Gen 1..5 upper bound, bytes per microsecond, before encoding overhead.
    unsigned ceiling = 0;
    bool checked = false;

    Traffic narrow(nvmlDevice_t gpu, const nvmlFieldValue_t* first) {
        // A one-second delta can lose multiple wraps. Take a short, timed pair.
        nvmlFieldValue_t last[2]{};
        for (int i = 0; i < 2; ++i) last[i].fieldId = first[i].fieldId;
        Sleep(20);
        if (nvmlDeviceGetFieldValues(gpu, 2, last) != NVML_SUCCESS) return {};
        auto rate = [&](int i) -> Reading {
            const auto& a = first[i];
            const auto& b = last[i];
            if (b.nvmlReturn != NVML_SUCCESS || b.valueType != NVML_VALUE_TYPE_UNSIGNED_INT)
                return {};
            return pcie::narrow_rate(a.value.uiVal, b.value.uiVal, a.timestamp, b.timestamp, ceiling);
        };
        return {rate(0), rate(1), false};
    }

    Traffic sample(nvmlDevice_t gpu) {
        if (!checked) {
            unsigned gen = 0, lanes = 0;
            if (nvmlDeviceGetMaxPcieLinkGeneration(gpu, &gen) == NVML_SUCCESS &&
                nvmlDeviceGetMaxPcieLinkWidth(gpu, &lanes) == NVML_SUCCESS)
                ceiling = pcie::limit(gen, lanes);
            checked = true;
        }
        if (!fallback) {
            nvmlFieldValue_t fields[2]{};
            fields[0].fieldId = NVML_FI_DEV_PCIE_COUNT_RX_BYTES;
            fields[1].fieldId = NVML_FI_DEV_PCIE_COUNT_TX_BYTES;
            const auto status = nvmlDeviceGetFieldValues(gpu, 2, fields);
            fallback = status == NVML_ERROR_NOT_SUPPORTED;
            if (status == NVML_SUCCESS) {
                for (const auto& f : fields) {
                    if (f.nvmlReturn != NVML_SUCCESS && f.nvmlReturn != NVML_ERROR_NOT_SUPPORTED)
                        return {}; // A transient error must not switch modes permanently.
                }
                if (ceiling && fields[0].nvmlReturn == NVML_SUCCESS &&
                    fields[1].nvmlReturn == NVML_SUCCESS &&
                    fields[0].valueType == NVML_VALUE_TYPE_UNSIGNED_INT &&
                    fields[1].valueType == NVML_VALUE_TYPE_UNSIGNED_INT)
                    return narrow(gpu, fields);
                for (const auto& f : fields) {
                    if (f.nvmlReturn == NVML_ERROR_NOT_SUPPORTED ||
                        (f.nvmlReturn == NVML_SUCCESS && f.valueType != NVML_VALUE_TYPE_UNSIGNED_LONG_LONG)) {
                        fallback = true;
                        break;
                    }
                    if (f.nvmlReturn != NVML_SUCCESS || f.timestamp <= 0) return {};
                }
            } else if (!fallback) {
                return {}; // Retry transient errors on the next request.
            }
            if (!fallback) {
                auto rate = [&](int i) -> Reading {
                    const auto old = previous[i];
                    const auto& now = fields[i];
                    previous[i] = now;
                    const auto us = now.timestamp - old.timestamp;
                    if (!old.timestamp || us <= 0 || us > 3000000 || now.value.ullVal < old.value.ullVal)
                        return {};
                    const double bytes = (now.value.ullVal - old.value.ullVal) * 1e6 / us;
                    if (bytes > 9e15) return {};
                    return static_cast<uint64_t>(bytes);
                };
                return {rate(0), rate(1), false};
            }
        }
        // Older drivers expose only a short window, not an interval average.
        auto burst = [&](nvmlPcieUtilCounter_t counter) -> Reading {
            const auto start = std::chrono::steady_clock::now();
            unsigned kb = 0;
            if (nvmlDeviceGetPcieThroughput(gpu, counter, &kb) != NVML_SUCCESS) return {};
            const auto elapsed = std::chrono::steady_clock::now() - start;
            return pcie::burst_rate(kb, std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count(),
                                    ceiling);
        };
        return {burst(NVML_PCIE_UTIL_RX_BYTES), burst(NVML_PCIE_UTIL_TX_BYTES), true};
    }
};

static void write_model(const char* model) {
    // Keep the line protocol intact even for unusual firmware strings.
    for (const char* p = model; *p; ++p) {
        if (*p < ' ' || *p > '~') {
            std::puts("");
            return;
        }
    }
    std::puts(model);
}

static nvmlDevice_t live_device(bool initialized) {
    char bus[32]{};
    nvmlDevice_t gpu{};
    // Only the engine knows the CUDA device after visibility filtering and reordering.
    if (std::fgets(bus, sizeof(bus), stdin) && initialized) {
        bus[std::strcspn(bus, "\r\n")] = '\0';
        if (*bus && nvmlDeviceGetHandleByPciBusId_v2(bus, &gpu) != NVML_SUCCESS)
            gpu = nullptr;
    }

    char cpu[49]{};
    int regs[4]{};
    __cpuid(regs, int(0x80000000u));
    if (static_cast<unsigned>(regs[0]) >= 0x80000004u) {
        for (int i = 0; i < 3; ++i) {
            __cpuid(regs, int(0x80000002u + i));
            std::memcpy(cpu + 16 * i, regs, sizeof(regs));
        }
    }
    char name[97]{};
    if (gpu && nvmlDeviceGetName(gpu, name, sizeof(name) - 1) != NVML_SUCCESS)
        name[0] = '\0';
    std::puts("QW-LIVE-1");
    write_model(cpu);
    write_model(name);
    std::fflush(stdout);
    return gpu;
}

int main(int argc, char** argv) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    PDH_HQUERY query{};
    PDH_HCOUNTER cpu{}, read{}, write{};
    if (PdhOpenQueryW(nullptr, 0, &query) == ERROR_SUCCESS) {
        PdhAddEnglishCounterW(query, L"\\Processor(_Total)\\% Processor Time", 0, &cpu);
        if (argc >= 2 && argv[1][0] >= 'A' && argv[1][0] <= 'Z') {
            wchar_t path[96];
            swprintf(path, 96, L"\\LogicalDisk(%lc:)\\Disk Read Bytes/sec", wchar_t(argv[1][0]));
            PdhAddEnglishCounterW(query, path, 0, &read);
            swprintf(path, 96, L"\\LogicalDisk(%lc:)\\Disk Write Bytes/sec", wchar_t(argv[1][0]));
            PdhAddEnglishCounterW(query, path, 0, &write);
        }
    }
    const bool initialized = nvmlInit_v2() == NVML_SUCCESS;
    const bool live = argc == 3 && std::strcmp(argv[2], "--live") == 0;
    const nvmlDevice_t gpu = live ? live_device(initialized) : nullptr;
    Pcie pcie;
    ULONGLONG last = 0;
    while (std::getchar() != EOF) {
        const auto now = GetTickCount64();
        const bool ok = query && PdhCollectQueryData(query) == ERROR_SUCCESS;
        const bool ready = ok && last && now - last <= 3000;
        last = ok ? now : 0;
        nvmlUtilization_t util{};
        const bool busy = gpu && nvmlDeviceGetUtilizationRates(gpu, &util) == NVML_SUCCESS;
        const Traffic traffic = gpu ? pcie.sample(gpu) : Traffic{};
        constexpr auto rate = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100;
        const Reading metrics[] = {ready ? formatted(cpu) : Reading{},
            busy ? Reading{util.gpu} : Reading{}, traffic.rx, traffic.tx,
            ready ? formatted(read, rate) : Reading{}, ready ? formatted(write, rate) : Reading{}};
        std::putchar('[');
        for (const auto& n : metrics) {
            if (n) std::printf("%llu,", static_cast<unsigned long long>(*n));
            else std::fputs("null,", stdout);
        }
        std::printf("%d]\n", int(traffic.short_sample));
        if (std::fflush(stdout) != 0 || std::ferror(stdout)) break;
    }
    if (initialized) nvmlShutdown();
    if (query) PdhCloseQuery(query);
}
