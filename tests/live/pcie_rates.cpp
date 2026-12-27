#include "../../native/cuda/src/pcie_rates.h"

using namespace pcie;
constexpr auto gen4 = limit(4, 16);
static_assert(gen4 == 32000 && limit(5, 16) == 64000);
static_assert(!limit(6, 16) && !limit(4, 0) && !limit(4, 33));

// Actual field timestamps, including delayed wakeups and a single wrap.
static_assert(narrow_rate(100, 1000100, 1, 20001, gen4) == 50000000);
static_assert(narrow_rate(100, 1000100, 1, 50001, gen4) == 20000000);
static_assert(narrow_rate(UINT32_MAX - 499999, 500000, 1, 20001, gen4) == 50000000);
static_assert(narrow_rate(42, 42, 1, 20001, gen4) == 0);
static_assert(!narrow_rate(42, 42, 1, 20001, 0));
static_assert(!narrow_rate(0, 1, 0, 20001, gen4));
static_assert(!narrow_rate(0, 1, 2, 1, gen4));
static_assert(!narrow_rate(0, 1, 1, 10000, gen4));
static_assert(narrow_rate(0, 1, 1, 134218, gen4).has_value());
static_assert(!narrow_rate(0, 1, 1, 134219, gen4));
static_assert(!narrow_rate(0, 640000001, 1, 20001, gen4));
static_assert(!narrow_rate(100, 99, 1, 20001, gen4));

// Reproduced RX spikes and an otherwise plausible delayed fallback.
static_assert(!burst_rate(146237046, 2533559, gen4));
static_assert(!burst_rate(38455273, 32292, gen4));
static_assert(!burst_rate(1024, 40001, gen4));
static_assert(burst_rate(1024, 30000, gen4) == 1048576);

// Transient failures must leave the sampler uninitialized. After recovery no
// more capability queries should run, and the physical limit must be active.
constexpr bool recovers(bool fail_generation) {
    LinkLimit link{};
    unsigned calls = 0;
    bool failed = false;
    auto query = [&](bool generation) -> std::optional<unsigned> {
        ++calls;
        if (!failed && generation == fail_generation) {
            failed = true;
            return {};
        }
        return generation ? 4u : 16u;
    };
    if (link.ready(query) || link.value) return false;
    if (!link.ready(query) || link.value != gen4) return false;
    const auto count = calls;
    return link.ready(query) && calls == count && !burst_rate(38455273, 32292, link.value);
}
static_assert(recovers(true));
static_assert(recovers(false));

constexpr bool unsupported_is_cached() {
    LinkLimit link{};
    unsigned calls = 0;
    auto query = [&](bool) -> std::optional<unsigned> { ++calls; return 0; };
    return link.ready(query) && link.ready(query) && link.value == 0 && calls == 1;
}
static_assert(unsupported_is_cached());

static_assert(wide_rate(0, 32000000000ULL, 1, 1000001, gen4) == 32000000000ULL);
static_assert(!wide_rate(0, 42000000000ULL, 1, 1000001, gen4));
static_assert(wide_rate(1000, 2000, 1, 500001, 0) == 2000);
static_assert(!wide_rate(1000, 999, 1, 500001, gen4));
static_assert(!wide_rate(0, 1, 1, 1, gen4));
