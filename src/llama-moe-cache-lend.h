// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Prompt-time loans of MoE cache slots (LLAMA_MOE_PROMPT_LEND, see llama_moe_cache::prompt_lend): the arithmetic only, no ggml,
// so it is unit tested on its own (tests/test-moe-cache-lend.cpp).
//
// A loan is a window [s0, s0 + n) of slots of one cache group. Its experts are evicted, then the whole chunks of the lendable
// device buffer that lie inside the window's bytes of each bank are unmapped (the device sees them free: a layer-major prompt
// group grows into them). Before the next small ubatch (decode) the chunks are mapped again and the evicted experts uploaded,
// so decode reads the same cache as without the loan. Windows of live loans never overlap.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// slots a group may still lend: at most cap (the max_frac share) minus what it holds already, and never so many that fewer than
// min(slots, experts) stay linked. A seed or a host lookup of one layer plans up to min(slots, experts) distinct experts against
// the group's slot count; with fewer slots linked (a loan, or a window that could not be mapped again) its eviction finds no
// candidate and aborts.
static inline int64_t llama_moe_cache_lend_spare(int64_t slots, int64_t experts, int64_t cap, int64_t held) {
    return std::max<int64_t>(0, std::min(cap, slots - experts) - held);
}

// bytes [begin, end) of a bank that a window covers; the whole chunks inside [begin + margin, end), as (offset, size), size 0 if none.
// margin keeps the first bytes of the window mapped: a kernel reading the slot before the window may read a little past its end
static inline std::pair<size_t, size_t> llama_moe_cache_lend_interior(size_t begin, size_t end, size_t chunk, size_t margin) {
    if (chunk == 0 || end <= begin + margin) {
        return { 0, 0 };
    }
    const size_t b = (begin + margin + chunk - 1)/chunk*chunk;
    const size_t e = end/chunk*chunk;
    if (e <= b) {
        return { 0, 0 };
    }
    return { b, e - b };
}

// bytes a window of n slots frees for sure wherever it starts: per bank of slot size nb[k], the window's bytes minus the margin
// minus up to one chunk at each end
static inline size_t llama_moe_cache_lend_min_freed(const std::vector<size_t> & nb, int64_t n, size_t chunk, size_t margin) {
    size_t res = 0;
    for (size_t b : nb) {
        const size_t bytes = (size_t) n*b;
        const size_t lost  = margin + 2*chunk;
        res += bytes > lost ? (bytes - lost)/chunk*chunk : 0;
    }
    return res;
}

// the fewest slots (at most n_max) whose window frees at least `bytes` wherever it starts, n_max if none does
static inline int64_t llama_moe_cache_lend_slots(const std::vector<size_t> & nb, size_t bytes, int64_t n_max, size_t chunk, size_t margin) {
    int64_t lo = 1, hi = n_max;
    if (n_max <= 0) {
        return 0;
    }
    if (llama_moe_cache_lend_min_freed(nb, n_max, chunk, margin) < bytes) {
        return n_max;
    }
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo)/2;
        if (llama_moe_cache_lend_min_freed(nb, mid, chunk, margin) >= bytes) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

// the window of n slots with no held slot (held_prefix: [n_slots + 1] prefix counts of the slots other loans hold) and the least
// value (a filled slot weighs 1 + its LRU class, an empty one 0), -1 if every window of n slots holds a held slot
static inline int32_t llama_moe_cache_lend_choose_window(int32_t n_slots, const int32_t * key_of, const int8_t * list_of,
        const std::vector<int32_t> & held_prefix, int32_t n) {
    if (n <= 0 || n > n_slots) {
        return -1;
    }
    std::vector<int64_t> pre(n_slots + 1, 0);
    for (int32_t s = 0; s < n_slots; ++s) {
        pre[s + 1] = pre[s] + (key_of[s] >= 0 ? 1 + list_of[s] : 0);
    }
    int32_t s0 = -1;
    int64_t v0 = INT64_MAX;
    for (int32_t s = 0; s + n <= n_slots; ++s) {
        if (held_prefix[s + n] - held_prefix[s] != 0) {
            continue;
        }
        const int64_t v = pre[s + n] - pre[s];
        if (v < v0) {
            v0 = v;
            s0 = s;
        }
    }
    return s0;
}

struct llama_moe_cache_lend_window {
    int32_t ig = -1; // cache group
    int32_t s0 = 0;  // first slot
    int32_t n  = 0;  // slots
    std::vector<std::pair<int32_t, int32_t>> evicted; // (slot, key) of the experts evicted at the loan
    std::vector<std::pair<size_t, size_t>>   ranges;  // (buffer offset, size) unmapped, one per bank at most
};

struct llama_moe_cache_lend_book {
    std::vector<llama_moe_cache_lend_window> win;

    bool empty() const { return win.empty(); }

    // [n_slots + 1] prefix counts of the slots of group ig in a window
    std::vector<int32_t> held_prefix(int32_t ig, int32_t n_slots) const {
        std::vector<int32_t> h(n_slots + 1, 0);
        std::vector<uint8_t> held(n_slots, 0);
        for (const auto & w : win) {
            if (w.ig != ig) {
                continue;
            }
            for (int32_t s = std::max(0, w.s0); s < std::min(n_slots, w.s0 + w.n); ++s) {
                held[s] = 1;
            }
        }
        for (int32_t s = 0; s < n_slots; ++s) {
            h[s + 1] = h[s] + held[s];
        }
        return h;
    }

    int64_t n_held(int32_t ig) const {
        int64_t n = 0;
        for (const auto & w : win) {
            n += w.ig == ig ? w.n : 0;
        }
        return n;
    }
};
