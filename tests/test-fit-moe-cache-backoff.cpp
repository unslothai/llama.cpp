// SPDX-License-Identifier: AGPL-3.0-only
// the --moe-cache-mib auto sizing loop (common_fit_moe_cache_search) against a mocked memory measurement: the cache is allocated in
// whole slots, so a budget a little above the target can stay above it after several 1 MiB steps; the back-off must then end at a
// smaller cache that fits instead of no cache, and change nothing when the plain tries already fit
#include "fit-moe-cache.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int fails = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

static const int64_t MiB = int64_t(1) << 20;

// device 0 usage = base + the budget rounded down to whole slots; overshoot = usage - target
struct mock_device {
    int64_t base;
    int64_t slot;
    int64_t target;
    int64_t cap = INT64_MAX; // ceiling reported back, as on a unified-memory device
    std::vector<int64_t> tried = {};

    int64_t operator()(int64_t cache, int64_t & cache_cap) {
        tried.push_back(cache);
        if (cap != INT64_MAX) {
            cache_cap = cap;
        }
        return base + (cache / slot) * slot - target;
    }
};

struct result {
    int64_t cache;
    int64_t cache_tested;
    int     n_tried;
    std::vector<int64_t> tried;
};

static result run(mock_device dev, int64_t cache, int64_t cache_min, bool backoff) {
    result r;
    r.cache = common_fit_moe_cache_search(cache, cache_min, backoff,
        [&](int64_t c, int64_t & cap) { return dev(c, cap); }, r.cache_tested, &r.n_tried);
    r.tried = dev.tried;
    return r;
}

static bool fits(const mock_device & dev, int64_t cache) {
    return dev.base + (cache / dev.slot) * dev.slot <= dev.target;
}

int main() {
    const int64_t base = 7649 * MiB;

    // 1. the first budget fits: one measurement, the same budget with and without the back-off
    {
        mock_device dev{base, 8*MiB, base + 7000*MiB};
        const result off = run(dev, 6208*MiB, 1933*MiB, false);
        const result on  = run(dev, 6208*MiB, 1933*MiB, true);
        check(off.cache == 6208*MiB && off.n_tried == 1, "first try fits: that budget, one try");
        check(on.cache == off.cache && on.n_tried == off.n_tried && on.tried == off.tried, "first try fits: back-off changes nothing");
    }

    // 2. the plain tries converge (try 2 fits): identical sequence with and without the back-off
    {
        mock_device dev{base, 2*MiB, base + 6205*MiB};
        const result off = run(dev, 6290*MiB, 1933*MiB, false);
        const result on  = run(dev, 6290*MiB, 1933*MiB, true);
        check(off.cache > 0 && fits(dev, off.cache) && off.n_tried <= common_fit_moe_cache_plain_tries(), "plain tries converge");
        check(on.cache == off.cache && on.tried == off.tried, "plain tries converge: back-off changes nothing");
    }

    // 3. the RTX 5060 Ti stall: an 8 MiB slot, the target half a MiB above a slot boundary, 7181 -> 7100 -> 7099 -> 7098 all overshoot
    {
        mock_device dev{base, 8*MiB, base + 7096*MiB - MiB/2};
        const result off = run(dev, 7181*MiB, 1933*MiB, false);
        check(off.cache == 0, "stall without the back-off: no cache (the old behaviour)");
        check(off.n_tried == common_fit_moe_cache_plain_tries(), "stall without the back-off: gives up after the plain tries");
        check(off.cache_tested == 7098*MiB, "stall without the back-off: last budget measured is 7098 MiB");
        const result on = run(dev, 7181*MiB, 1933*MiB, true);
        check(on.cache > 0 && fits(dev, on.cache), "stall with the back-off: a cache that fits");
        check(on.cache >= 7080*MiB, "stall with the back-off: within a few slots of the target");
        check(std::vector<int64_t>(on.tried.begin(), on.tried.begin() + off.n_tried) == off.tried, "back-off starts after the plain tries");
        for (size_t i = 1; i < on.tried.size(); i++) {
            check(on.tried[i] < on.tried[i - 1], "budgets strictly decrease");
        }
    }

    // 4. a much larger stall (a 512 MiB slot): the doubling step still reaches a fitting cache within the tries
    {
        mock_device dev{base, 512*MiB, base + 5120*MiB - MiB/2};
        const result on = run(dev, 5630*MiB, 1933*MiB, true);
        check(on.cache > 0 && fits(dev, on.cache), "large slot: a cache that fits");
        check(on.cache >= 4608*MiB, "large slot: no more than one slot below the target");
    }

    // 5. nothing fits at or above the minimum: no cache, never a budget below the minimum
    {
        mock_device dev{base, 8*MiB, base + 1000*MiB};
        const result on = run(dev, 3000*MiB, 1933*MiB, true);
        check(on.cache == 0, "below the minimum: no cache");
        for (int64_t c : on.tried) {
            check(c >= 1933*MiB, "never measures below the minimum");
        }
        const result none = run(dev, 1000*MiB, 1933*MiB, true);
        check(none.cache == 0 && none.n_tried == 0 && none.cache_tested == 1000*MiB, "start below the minimum: nothing measured");
        const result nomin = run(dev, 3000*MiB, 0, true);
        check(nomin.cache == 0 && nomin.n_tried == 0, "no minimum (not a MoE placement): nothing measured");
    }

    // 6. a ceiling from the measurement (unified memory) is applied to the next budget, also during the back-off
    {
        mock_device dev{base, 8*MiB, base + 7096*MiB - MiB/2};
        dev.cap = 7000*MiB + 123;
        const result on = run(dev, 7181*MiB, 1933*MiB, true);
        check(on.tried.size() >= 2 && on.tried[1] == 7000*MiB, "ceiling applied and rounded down to a MiB");
        check(on.cache > 0 && fits(dev, on.cache) && on.cache <= 7000*MiB, "ceiling: a cache that fits under it");
    }

    if (fails == 0) {
        printf("test-fit-moe-cache-backoff: OK\n");
    }
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
