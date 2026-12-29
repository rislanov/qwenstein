#include "doorbell.cuh"
#include "expert_stream.cuh"
#include "gdn.cuh"
#include "phase_profile.cuh"
#include "prefill_stream.cuh"
#include "qsa_batch.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvml.h>

#include <algorithm>
#include <cstdio>
#include <new>

namespace {
constexpr size_t mib = 1024 * 1024;
constexpr size_t align(size_t bytes) { return (bytes + 255) & ~size_t{255}; }
constexpr size_t dense_bytes = 2'560'365'056; // Original 760 dense GGUF tensors.
constexpr size_t dense_region = 2'560'372'736; // Each tensor starts at a 256-byte boundary.

#ifdef QW_ADA_ONLY
constexpr bool include_ampere = false;
constexpr auto required_cc = "8.9";
#else
constexpr bool include_ampere = true;
constexpr auto required_cc = "8.6 or 8.9";
#endif

// Allow 256 MiB of reporting variance for both nominal board sizes.
// Free VRAM is checked independently after the CUDA workspaces are ready.
constexpr bool compact_device(size_t total) { return total < (12 * 1024 - 256) * mib; }

constexpr bool supported_device(int major, int minor, size_t total) {
    return major == 8 && (minor == 9 || (include_ampere && minor == 6)) &&
           total >= (8 * 1024 - 256) * mib;
}

static_assert(supported_device(8, 6, 12'288 * mib) == include_ampere);
static_assert(supported_device(8, 9, 12'032 * mib));
static_assert(supported_device(8, 9, 24'576 * mib));
static_assert(!compact_device(12'032 * mib));
static_assert(compact_device(12'032 * mib - 1));
static_assert(supported_device(8, 6, 8'192 * mib) == include_ampere);
static_assert(supported_device(8, 9, 7'936 * mib));
static_assert(!supported_device(8, 9, 7'936 * mib - 1));
static_assert(!supported_device(8, 0, 40'960 * mib));
static_assert(!supported_device(8, 7, 16'384 * mib));
static_assert(!supported_device(12, 0, 32'768 * mib));

bool check_device(const cudaDeviceProp& props) {
    if (supported_device(props.major, props.minor, props.totalGlobalMem)) return true;
    std::fprintf(stderr, "Unsupported GPU: %s (compute capability %d.%d, %zu MiB VRAM). "
                 "This build requires compute capability %s and at least 8 GB of VRAM.\n",
                 props.name, props.major, props.minor, props.totalGlobalMem / mib, required_cc);
    return false;
}

constexpr size_t geometry_free(size_t actual, size_t primary, bool force_fallback = false) {
    if (primary == 0) return actual;
    if (!force_fallback && actual >= primary) return primary;
    const size_t fallback = primary - 512 * mib;
    return actual >= fallback ? fallback : 0;
}

static_assert(geometry_free(11'000 * mib, 10'500 * mib) ==
              geometry_free(10'700 * mib, 10'500 * mib));
static_assert(geometry_free(10'500 * mib, 10'500 * mib) == 10'500 * mib);
static_assert(geometry_free(10'499 * mib, 10'500 * mib) == 9'988 * mib);
static_assert(geometry_free(9'988 * mib, 10'500 * mib) == 9'988 * mib);
static_assert(geometry_free(9'987 * mib, 10'500 * mib) == 0);
static_assert(geometry_free(9'987 * mib, 0) == 9'987 * mib);
static_assert(geometry_free(6'656 * mib, 6'656 * mib) == 6'656 * mib);
static_assert(geometry_free(6'656 * mib - 1, 6'656 * mib) == 6'144 * mib);
static_assert(geometry_free(6'144 * mib, 6'656 * mib) == 6'144 * mib);
static_assert(geometry_free(6'144 * mib - 1, 6'656 * mib) == 0);

static_assert(geometry_free(11'000 * mib, 6'656 * mib, true) == 6'144 * mib);
static_assert(geometry_free(6'144 * mib - 1, 6'656 * mib, true) == 0);

constexpr size_t long_primary = 15'293'104'128ULL;
constexpr size_t long_fallback = long_primary - 512 * mib;
static_assert(geometry_free(long_primary, long_primary) == long_primary);
static_assert(geometry_free(long_primary - 1, long_primary) == long_fallback);
static_assert(geometry_free(long_fallback, long_primary) == long_fallback);
static_assert(geometry_free(long_fallback - 1, long_primary) == 0);

constexpr size_t geometry_after_rejection(size_t attempted, size_t primary, int status) {
    return status == QW_ENOMEM && attempted == primary ? primary - 512 * mib : 0;
}

static_assert(geometry_after_rejection(10'500 * mib, 10'500 * mib, QW_ENOMEM) == 9'988 * mib,
              "retry a rejected primary allocation at the fixed fallback floor");
static_assert(geometry_after_rejection(9'988 * mib, 10'500 * mib, QW_ENOMEM) == 0);
static_assert(geometry_after_rejection(10'500 * mib, 10'500 * mib, QW_ECUDA) == 0);

// Auto VRAM v1 uses the original primary as its anchor. Below that
// anchor, preserve the exact original primary/fallback admission pair.
constexpr size_t standard_primary = long_primary - 4096 * mib;
constexpr size_t expanded_top = long_primary + 8192 * mib;
constexpr size_t step_bytes = 512 * mib;

constexpr size_t expanded_free(size_t actual, size_t ceiling, size_t legacy) {
    const size_t bounded = actual < ceiling ? actual : ceiling;
    if (bounded < legacy) return geometry_free(bounded, legacy);
    return legacy + ((bounded - legacy) / step_bytes) * step_bytes;
}

constexpr size_t expanded_retry(size_t actual, size_t attempted, size_t legacy, int status) {
    // On reaching stage 1, its primary is already admitted. Preserve the
    // original retry even if WDDM reports less free memory after the commit.
    if (attempted <= legacy) return geometry_after_rejection(attempted, legacy, status);
    return status == QW_ENOMEM ? expanded_free(actual, attempted - step_bytes, legacy) : 0;
}

constexpr bool check_expanded_boundaries(size_t legacy, size_t ceiling) {
    for (size_t level = legacy - step_bytes; level <= ceiling; level += step_bytes) {
        const size_t lower = level < legacy ? 0 : level - step_bytes;
        if (expanded_free(level - 1, ceiling, legacy) != lower ||
            expanded_free(level, ceiling, legacy) != level ||
            expanded_free(level + 1, ceiling, legacy) != level ||
            expanded_retry(SIZE_MAX, level, legacy, QW_ENOMEM) != lower ||
            expanded_retry(SIZE_MAX, level, legacy, QW_ECUDA) != 0) return false;
    }
    return expanded_free(SIZE_MAX, ceiling, legacy) == ceiling;
}
static_assert(expanded_retry(0, standard_primary, standard_primary, QW_ENOMEM) == standard_primary - step_bytes);
static_assert(expanded_retry(0, long_primary, long_primary, QW_ENOMEM) == long_fallback);
static_assert(check_expanded_boundaries(standard_primary, long_primary));
static_assert(check_expanded_boundaries(standard_primary, expanded_top));
static_assert(check_expanded_boundaries(long_primary, expanded_top));
static_assert(expanded_retry(long_primary - 1, expanded_top, long_primary, QW_ENOMEM) == long_fallback);

struct GeometryAdmission {
    size_t primary;
    uint64_t& actual;
    uint64_t& selected;
    size_t legacy = 0; // Nonzero only for the opt-in, versioned entry point.
};

int allocate_arena(qw_ctx& ctx, size_t fixed, size_t available, size_t requested,
        size_t min_free, bool fixed_geometry, size_t before, size_t level) {
    const bool fit = (ctx.config.flags & QW_FLAG_FIT_EXPERT_BUDGET) != 0;
    const bool retry_smaller = fit && !fixed_geometry;
    auto& budget = ctx.budget;
    const size_t tables = budget.table_bytes - align(sizeof(QvDev));
    budget.expert_budget_bytes = fit ? std::min(requested, available) : requested;
    if (available < budget.expert_budget_bytes) return QW_ENOMEM;
    for (int attempt = 0; attempt < 3; ++attempt) {
        budget.arena_bytes = fixed + budget.expert_budget_bytes;
        const auto allocation = cudaMalloc(&ctx.arena, budget.arena_bytes);
        size_t reduce = 256 * mib;
        if (allocation == cudaSuccess) {
            const size_t start = ctx.prefill ? 0 : dense_region;
            const size_t bytes = ctx.prefill ? budget.arena_bytes : fixed - dense_region;
            if (cudaMemsetAsync(ctx.arena + start, 0, bytes, ctx.compute) != cudaSuccess ||
                cudaMemsetAsync(ctx.arena + fixed - tables, 0xFF, tables, ctx.compute) != cudaSuccess ||
                cudaStreamSynchronize(ctx.compute) != cudaSuccess) return QW_ECUDA;
            size_t after, total;
            if (cudaMemGetInfo(&after, &total) != cudaSuccess) return QW_ECUDA;
            if (after >= min_free) return QW_OK;
            if (!retry_smaller) {
                std::fprintf(stderr, "arena rejected: reason=post-allocation-headroom level=%zu "
                             "free_before=%zu free_after=%zu required=%zu\n",
                             level, before, after, min_free);
                return QW_ENOMEM;
            }
            reduce = align(min_free - after) + 128 * mib;
            if (cudaFree(ctx.arena) != cudaSuccess) return QW_ECUDA;
            ctx.arena = nullptr;
            std::fprintf(stderr, "arena VRAM after allocation %zu MiB, reducing expert cap by %zu MiB\n",
                         after / mib, reduce / mib);
        } else if (allocation != cudaErrorMemoryAllocation) {
            return QW_ECUDA;
        } else {
            cudaGetLastError();
            if (!retry_smaller) {
                size_t after, total;
                if (cudaMemGetInfo(&after, &total) != cudaSuccess) return QW_ECUDA;
                std::fprintf(stderr, "arena rejected: reason=allocation level=%zu "
                             "free_before=%zu free_after=%zu required=%zu\n", level, before, after,
                             static_cast<size_t>(budget.arena_bytes));
                return QW_ENOMEM;
            }
            std::fprintf(stderr, "arena allocation of %zu MiB rejected, reducing expert cap by %zu MiB\n",
                         budget.arena_bytes / mib, reduce / mib);
        }
        const size_t lease = ctx.prefill_stream ? qw_prefill_lease(ctx.config, prefill_small_rows) : 0;
        if (budget.expert_budget_bytes < reduce || budget.expert_budget_bytes - reduce < lease)
            return QW_ENOMEM;
        budget.expert_budget_bytes -= reduce;
    }
    return QW_ENOMEM;
}

int initialize(qw_ctx& ctx, const uint64_t* expert_limit, GeometryAdmission* geometry) {
    auto& cfg = ctx.config;
    auto& b = ctx.budget;
    b.dense_bytes = dense_bytes;
    b.dense_alignment_bytes = dense_region - dense_bytes;
    b.kv_bytes = align(size_t(cfg.capacity) * 10 * 2 * 2 * 272);
    b.index_bytes = align((cfg.capacity / 4 + 3ULL) * 10 * 128 * sizeof(uint16_t));
    const bool rollback = (cfg.flags & QW_FLAG_WINDOW_ROLLBACK) != 0;
    const size_t primary_gdn_bytes = gdn_matrix_bytes + gdn_ring_bytes;
    b.gdn_bytes = primary_gdn_bytes + (rollback ? gdn_matrix_bytes : 0);
    b.ple_bytes = align(9ULL * 8192 * sizeof(float));
    // Shared GDN, QSA, HC, MoE and output scratch for one decode/verify window.
    const size_t per_token = 248320 + 2 * 8192 + 12288 + 8192 + 5 * 4096 + 512
        + cfg.capacity / 4 + 2051 + 16 * 2051 + 17 * 16 * 256 + 8 * (2 * 512 + 2048);
    b.scratch_bytes = align(std::max(per_token * cfg.max_window * sizeof(float),
        qw_executor_scratch(cfg.capacity, cfg.max_window)));
    const size_t other_snapshot_bytes = b.ple_bytes + 10 * 3 * 128 * sizeof(uint16_t) + sizeof(QvDev);
    const size_t full_snapshot_bytes = align(primary_gdn_bytes + other_snapshot_bytes);
    const size_t rollback_bytes = rollback ? align(gdn_ring_bytes + other_snapshot_bytes) : 0;
    b.checkpoint_bytes = full_snapshot_bytes + rollback_bytes;
    b.table_bytes = align(sizeof(QvDev)) + 2 * QW_LAYERS * QW_EXPERTS * sizeof(int32_t);
    const size_t fixed = dense_region + b.kv_bytes + b.index_bytes + b.gdn_bytes + b.ple_bytes
        + b.scratch_bytes + b.checkpoint_bytes + b.table_bytes;
    constexpr size_t experts = QW_INITIAL_SLOTS[0] * qw_slot_bytes(0)
        + QW_INITIAL_SLOTS[1] * qw_slot_bytes(1) + QW_INITIAL_SLOTS[2] * qw_slot_bytes(2);
    constexpr size_t all_experts = QW_EXPERTS * (8 * qw_slot_bytes(0)
        + 24 * qw_slot_bytes(1) + 8 * qw_slot_bytes(2));
    static_assert(experts == 6832 * mib && all_experts == 19216 * mib);
    size_t requested_experts = experts;
    if (expert_limit) {
        requested_experts = std::min<uint64_t>(experts, *expert_limit);
        if (!(cfg.flags & QW_FLAG_DECODE_ONLY))
            requested_experts = std::max(requested_experts, qw_prefill_lease(cfg, prefill_small_rows));
    }

    if (cudaStreamCreateWithFlags(&ctx.compute, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ctx.copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx.copied, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx.completed, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx.graph_completed, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc(&ctx.host_token, sizeof(QvTokenExchange), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&ctx.device_token, ctx.host_token, 0) != cudaSuccess) return QW_ECUDA;
    *ctx.host_token = {};
    if (cfg.max_window > 1) {
        if (cudaHostAlloc(&ctx.host_window, sizeof(QvWindowExchange), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&ctx.device_window, ctx.host_window, 0) != cudaSuccess) return QW_ECUDA;
        *ctx.host_window = {};
    }
    size_t free_bytes, total_bytes;
    size_t first_forward_bytes = 0;
    if (!(cfg.flags & QW_FLAG_DECODE_ONLY)) {
        int status = qw_prefill_prepare(ctx);
        if (status == QW_OK) status = qw_qsa_batch_prepare(ctx);
        if (status == QW_OK) status = qw_prefill_stream_prepare(ctx);
        if (status != QW_OK) return status;
        // The first 4K forward used another 138 MiB after session creation.
        if (cfg.capacity > 4096 || expert_limit || (cfg.flags & QW_FLAG_COMPACT))
            first_forward_bytes = 160 * mib;
    }
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return QW_ECUDA;
    const size_t legacy = geometry ? geometry->legacy : 0;
    size_t sizing_free = legacy ? expanded_free(free_bytes, geometry->primary, legacy)
        : geometry_free(free_bytes, geometry ? geometry->primary : 0,
                        (cfg.flags & QW_FLAG_FORCE_FALLBACK) != 0);
    if (geometry) geometry->actual = free_bytes;
    for (;;) {
        if (geometry) geometry->selected = sizing_free;
        // Prefill temporarily borrows the end of the expert pool. Check its
        // minimum here, but leave those bytes in the budget for decode.
        const size_t lease = ctx.prefill_stream ? qw_prefill_lease(cfg, prefill_small_rows) : 0;
        const size_t arena_minimum = first_forward_bytes + fixed + lease;
        if (sizing_free < cfg.vram_reserve || sizing_free - cfg.vram_reserve < arena_minimum) {
            if (geometry) {
                const size_t floor = (legacy ? legacy : geometry->primary) - step_bytes;
                const size_t required = cfg.vram_reserve <= SIZE_MAX - arena_minimum
                    ? cfg.vram_reserve + arena_minimum : SIZE_MAX;
                std::fprintf(stderr, "fixed geometry rejected: reason=admission level=%zu "
                             "free_before=%zu free_after=%zu required=%zu\n",
                             sizing_free ? sizing_free : floor, free_bytes, free_bytes,
                             std::max(required, floor));
            }
            return QW_ENOMEM;
        }
        const size_t available = sizing_free - cfg.vram_reserve - first_forward_bytes - fixed;
        const bool expanded = legacy && sizing_free > legacy;
        const int status = allocate_arena(ctx, fixed, available, expanded ? all_experts : requested_experts,
            QW_MIN_FREE_BYTES + first_forward_bytes, geometry != nullptr, free_bytes, sizing_free);
        if (status == QW_OK) break;
        if (!geometry || status != QW_ENOMEM) return status;
        if (ctx.arena && cudaFree(ctx.arena) != cudaSuccess) return QW_ECUDA;
        ctx.arena = nullptr;
        if (expanded && cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return QW_ECUDA;
        sizing_free = legacy ? expanded_retry(free_bytes, sizing_free, legacy, status)
            : geometry_after_rejection(sizing_free, geometry->primary, status);
        if (!sizing_free) return status;
    }
    if (b.expert_budget_bytes < prefill_joined_lease_bytes || cfg.capacity < prefill_joined_rows) {
        cfg.prefill_chunk = std::min(cfg.prefill_chunk, uint32_t(prefill_attention_rows));
    }

    // A failed primary allocation may have selected the lower tier. The host
    // workspace was prepared for 4096 rows and can serve either chunk size.
    if (qw_shared_prefill_ring(cfg) && b.expert_budget_bytes < qw_prefill_lease(cfg, prefill_attention_rows)) {
        cfg.prefill_chunk = prefill_small_rows;
    }

    uint8_t* cursor = ctx.arena + dense_region;
    const auto take = [&](size_t bytes) { auto* base = cursor; cursor += bytes; return base; };
    ctx.kv = take(b.kv_bytes);
    ctx.index = take(b.index_bytes);
    ctx.gdn = take(primary_gdn_bytes);
    if (rollback) ctx.gdn_shadow = reinterpret_cast<float*>(take(gdn_matrix_bytes));
    ctx.ple = take(b.ple_bytes);
    ctx.scratch = take(b.scratch_bytes);
    ctx.checkpoint = take(full_snapshot_bytes);
    if (rollback) ctx.window_checkpoint = take(rollback_bytes);
    ctx.dev = reinterpret_cast<QvDev*>(take(align(sizeof(QvDev))));
    const size_t tables = b.table_bytes - align(sizeof(QvDev));
    ctx.slot_table = reinterpret_cast<int32_t*>(take(tables));
    ctx.pool[0] = cursor;
    return ctx.prefill_stream ? qw_prefill_stream_layout(ctx) : QW_OK;
}

int prepare_device(int& device, uint32_t* compact = nullptr, uint64_t* total_bytes = nullptr) {
    const int primary = qw_prepare_primary(nullptr);
    if (primary != QW_OK) return primary;
    cudaDeviceProp props{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&props, device) != cudaSuccess || !check_device(props)) return QW_ECUDA;
    if (compact) *compact = compact_device(props.totalGlobalMem);
    if (total_bytes) *total_bytes = props.totalGlobalMem;
    return QW_OK;
}
}

int qw_device_profile(uint32_t* compact) {
    if (!compact) return QW_EINVAL;
    int device;
    return prepare_device(device, compact);
}

int qw_device_memory(uint32_t* compact, uint64_t* total_bytes) {
    if (!compact || !total_bytes) return QW_EINVAL;
    int device;
    return prepare_device(device, compact, total_bytes);
}

int qw_check_device() {
    int device;
    return prepare_device(device);
}

int qw_info(qw_ctx*, char* json, size_t cap) {
    if (!json || cap == 0) return QW_EINVAL;
    unsigned context_flags = 0;
    const int primary = qw_prepare_primary(&context_flags);
    if (primary != QW_OK) return primary;

    int device, runtime_version, can_wait_nor;
    size_t free_bytes, total_bytes;
    cudaDeviceProp props{};
    char pci_bus_id[32];
    CUdevice driver_device;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&props, device) != cudaSuccess ||
        cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device) != cudaSuccess ||
        cudaRuntimeGetVersion(&runtime_version) != cudaSuccess ||
        cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
        cuDeviceGet(&driver_device, device) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&can_wait_nor, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR,
                             driver_device) != CUDA_SUCCESS) {
        return QW_ECUDA;
    }

    check_device(props); // Keep diagnostics available even when inference is unsupported.
    if (nvmlInit_v2() != NVML_SUCCESS) return QW_ECUDA;
    char driver[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
    nvmlDevice_t nvml_device;
    unsigned int gen, width;
    const bool nvml_ok =
        nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id, &nvml_device) == NVML_SUCCESS &&
        nvmlSystemGetDriverVersion(driver, sizeof(driver)) == NVML_SUCCESS &&
        nvmlDeviceGetMaxPcieLinkGeneration(nvml_device, &gen) == NVML_SUCCESS &&
        nvmlDeviceGetMaxPcieLinkWidth(nvml_device, &width) == NVML_SUCCESS;
    nvmlShutdown();
    if (!nvml_ok) return QW_ECUDA;

    char name[2 * sizeof(props.name) + 1];
    char* escaped = name;
    for (const char* c = props.name; *c; ++c) {
        if (*c == '"' || *c == '\\') *escaped++ = '\\';
        *escaped++ = *c;
    }
    *escaped = '\0';
    constexpr size_t mib = 1024 * 1024;
    const int written = std::snprintf(
        json, cap,
        "{\"gpu\":\"%s\",\"sm\":%d,\"vram_free_mib\":%zu,\"vram_total_mib\":%zu,"
        "\"driver\":\"%s\",\"cuda\":\"%d.%d\",\"pcie_gen\":%u,\"pcie_width\":%u,"
        "\"can_map_host_memory\":%d,\"can_use_stream_wait_value_nor\":%d,\"context_schedule\":%u}",
        name, 10 * props.major + props.minor, free_bytes / mib, total_bytes / mib,
        driver, runtime_version / 1000, runtime_version % 1000 / 10, gen, width,
        props.canMapHostMemory, can_wait_nor, context_flags & CU_CTX_SCHED_MASK);
    return written >= 0 && static_cast<size_t>(written) < cap ? QW_OK : QW_EINVAL;
}

static int open_context(const qw_config* config, qw_ctx** out, const uint64_t* expert_limit,
        GeometryAdmission* geometry = nullptr) {
    if (!out) return QW_EINVAL;
    *out = nullptr;
    if (!config || !config->capacity || config->capacity > 1'048'576 ||
        !config->max_window || config->max_window > QW_MAX_WINDOW || !config->prefill_chunk ||
        config->prefill_chunk > prefill_joined_rows || config->vram_reserve < QW_MIN_FREE_BYTES ||
        ((config->flags & QW_FLAG_WINDOW_ROLLBACK) && config->max_window == 1)) return QW_EINVAL;

    int device;
    uint32_t compact_device_required = 0;
    const int ready = prepare_device(device, &compact_device_required);
    if (ready != QW_OK) return ready;
    const bool compact = (config->flags & QW_FLAG_COMPACT) != 0;
    if (compact_device_required && !compact) {
        std::fprintf(stderr, "This device requires the fixed 8 GB profile. "
                     "The requested diagnostic mode does not use that profile.\n");
        return QW_EINVAL;
    }
    if (((config->flags & QW_FLAG_FORCE_FALLBACK) && !compact) ||
        (compact && (!geometry || config->capacity > 131'072 ||
                     config->prefill_chunk != prefill_attention_rows))) return QW_EINVAL;
    auto* ctx = new (std::nothrow) qw_ctx{};
    if (!ctx) return QW_ENOMEM;
    ctx->config = *config;
    ctx->cuda_ordinal = device;
    const int status = initialize(*ctx, expert_limit, geometry);
    if (status != QW_OK) {
        qw_close(ctx);
        return status;
    }
    *out = ctx;
    return QW_OK;
}

// Use the ordinal selected at context creation, never the polling thread's device.
int qw_device_pci_bus_id(const qw_ctx* ctx, char* id, int cap) {
    if (!ctx || !id || cap < 16) return QW_EINVAL;
    CUdevice device;
    return cuDeviceGet(&device, ctx->cuda_ordinal) == CUDA_SUCCESS &&
           cuDeviceGetPCIBusId(id, cap, device) == CUDA_SUCCESS ? QW_OK : QW_ECUDA;
}

int qw_open(const qw_config* config, qw_ctx** out) {
    return open_context(config, out, nullptr);
}

extern "C" QW_API int qw_open_budgeted(const qw_config* config, uint64_t expert_bytes, qw_ctx** out) {
    return open_context(config, out, &expert_bytes);
}

extern "C" QW_API int qw_open_fixed_geometry(const qw_config* config, uint64_t primary,
        uint64_t* actual, uint64_t* selected, qw_ctx** out) {
    if (!config || primary <= 512 * mib || !actual || !selected) return QW_EINVAL;
    GeometryAdmission geometry{primary, *actual, *selected};
    return open_context(config, out, nullptr, &geometry);
}

extern "C" QW_API int qw_open_expanded_v1(const qw_config* cfg, uint64_t ceiling,
        uint64_t* actual, uint64_t* selected, qw_ctx** out) {
    if (!cfg || !out || !actual || !selected || cfg->prefill_chunk != prefill_joined_rows ||
        cfg->vram_reserve < QW_MIN_FREE_BYTES + 384 * mib ||
        !(cfg->flags & QW_FLAG_FIT_EXPERT_BUDGET) ||
        (cfg->flags & (QW_FLAG_COMPACT | QW_FLAG_FORCE_FALLBACK | QW_FLAG_FITTED_HC0 | QW_FLAG_DECODE_ONLY)) ||
        (cfg->capacity != 131072 && cfg->capacity != 262144 && cfg->capacity != 524288)) return QW_EINVAL;
    int device;
    uint64_t total = 0;
    const int ready = prepare_device(device, nullptr, &total);
    if (ready != QW_OK) return ready;
    const size_t legacy = cfg->capacity == 524288 ? long_primary : standard_primary;
    const size_t allowed = total >= 24320 * mib ? expanded_top : long_primary;
    if (total < 16128 * mib || ceiling != allowed || ceiling <= legacy) return QW_EINVAL;
    GeometryAdmission geometry{ceiling, *actual, *selected, legacy};
    return open_context(cfg, out, nullptr, &geometry);
}

int qw_release_graphs(qw_ctx& ctx) {
    int result = QW_OK;
    const auto release = [&](cudaGraphExec_t& exec) {
        if (!exec) return;
        if (cudaGraphExecDestroy(exec) == cudaSuccess) {
            exec = nullptr;
        } else {
            result = QW_ECUDA;
        }
    };
    release(ctx.decode_graph);
    release(ctx.ingest_graph);
    for (auto& exec : ctx.window_graphs) release(exec);
    for (auto& exec : ctx.suffix_ingest_graphs) release(exec);
    for (auto& exec : ctx.suffix_head_graphs) release(exec);
    return result;
}

void qw_close(qw_ctx* ctx) {
    if (!ctx) return;
    if (ctx->copy) cudaStreamSynchronize(ctx->copy);
    if (ctx->compute) cudaStreamSynchronize(ctx->compute);
    qw_release_graphs(*ctx);
    delete ctx->profile;
    qw_adapt_drop(*ctx);
    qw_prefill_stream_drop(*ctx);
    qw_prefill_drop(*ctx);
    qw_qsa_batch_drop(*ctx);
    if (ctx->baseline_mapped_staging) cudaFree(ctx->baseline_mapped_staging);
    if (ctx->baseline_mapped_hits) cudaFree(ctx->baseline_mapped_hits);
    if (ctx->baseline_resident_device) cudaFree(ctx->baseline_resident_device);
    if (ctx->arena) cudaFree(ctx->arena);
    if (ctx->host_window) cudaFreeHost(ctx->host_window);
    if (ctx->host_token) cudaFreeHost(ctx->host_token);
    if (ctx->copied) cudaEventDestroy(ctx->copied);
    if (ctx->completed) cudaEventDestroy(ctx->completed);
    if (ctx->graph_completed) cudaEventDestroy(ctx->graph_completed);
    if (ctx->copy) cudaStreamDestroy(ctx->copy);
    if (ctx->compute) cudaStreamDestroy(ctx->compute);
    delete ctx;
}

int qw_stats(qw_ctx* ctx, void* out, size_t bytes) {
    if (!ctx || !out || bytes < sizeof(qw_budget)) return QW_EINVAL;
    size_t free_bytes, total_bytes;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return QW_ECUDA;
    ctx->budget.vram_free_bytes = free_bytes;
    *static_cast<qw_budget*>(out) = ctx->budget;
    return QW_OK;
}
