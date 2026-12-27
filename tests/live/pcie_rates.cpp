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
