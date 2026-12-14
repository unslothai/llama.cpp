// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <functional>

// --moe-cache-mib auto sizing loop, separate from the measurement so it can be tested on its own
//   - measure(cache, cache_cap) returns how many bytes device 0 ends up above the target with a cache budget of cache (<= 0 fits)
//     and may lower cache_cap, a ceiling for the next budget
//   - the first common_fit_moe_cache_plain_tries() tries shrink by the overshoot; with backoff, more tries follow whose step
//     doubles from 2 MiB, so a cache allocated in whole slots that stays above the target by less than a step still ends fitting
//   - returns the budget that fits, 0 if none at or above cache_min did; cache_tested = the last budget measured
int64_t common_fit_moe_cache_search(
        int64_t cache, int64_t cache_min, bool backoff,
        const std::function<int64_t(int64_t cache, int64_t & cache_cap)> & measure, int64_t & cache_tested, int * n_tried = nullptr);

int common_fit_moe_cache_plain_tries();

// LLAMA_MOE_CACHE_AUTO_BACKOFF (default 1): 0 gives up on the MoE cache after the plain tries
bool common_fit_moe_cache_backoff_enabled();
