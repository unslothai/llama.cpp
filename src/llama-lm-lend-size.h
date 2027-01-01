// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// the size of the MoE cache prompt loan of a layer-major group (LLAMA_MOE_PROMPT_LEND, llama_context::decode_layer_major), sized
// from the growth the scheduler measures (LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH, default on; 0 restores the earlier ask).
//
// DeepSeek-V4.1 on an RTX 5090, a 32K prompt in groups of up to 32: the up-front ask came from the guard's estimate of about 25 MiB
// per member ("prompt loan: 2848 MiB of 2820.94 asked"); the scheduler then measured a growth of 3569.33 MiB for ubatches [0, 29),
// about 123 MiB per member, with 3164.56 MiB free. Its second ask was skipped because the growth was above the merged graph cap
// (LLAMA_MOE_LAYER_MAJOR_GROW_MIB, 1024), and the alloc limit would have refused the graph at that cap anyway, so the group was split
// in halves and the routed experts were uploaded twice. LLAMA_MOE_LAYER_MAJOR_LEND_RETRY did not help: it reclaims the compute
// buffers of idle peer contexts (none on that server), it never asks the MoE cache.
//
// With the switch on:
// - the second ask before a split covers the measured growth plus the staging slots the graph still allocates (the alloc limit
//   did not count them, which is how the first 16-member group of a G16L server ran out of memory after its check passed), above
//   the cap too, and a range it covers runs with the alloc limit raised to its growth;
// - the growth per member measured on the first range of a group is kept per mode (prefetch / sync) with the position it was
//   measured at, and the up-front ask of a later group that ends at or past that position uses it where it is above the estimate.
// The loan share (LLAMA_MOE_PROMPT_LEND_FRAC) still bounds every ask; a group the share cannot cover is split as before.

// the growth of one more member: a graph of `members` ubatches grew the compute buffers by `over` (the first member fits in the
// buffers of the usual graphs, as in the guard's need: base + (k - 1) x per member)
static inline size_t llama_lm_member_growth(size_t over, size_t members) {
    return members >= 2 ? over/(members - 1) : 0;
}

// what to borrow so that a graph growing the compute buffers by `over`, plus `pending` bytes of staging slots it still allocates,
// leaves `headroom` of `free_now` free; 0 when it fits
static inline size_t llama_lm_topup_ask(size_t over, size_t pending, size_t headroom, size_t free_now, size_t margin) {
    const size_t want = over + pending + headroom;
    return want > free_now ? want - free_now + margin : 0;
}

// the staging slots, fewer than the `depth` that `pending` was measured with, that leave `headroom` of `free_now` free beside a graph growing the
// compute buffers by `over`. At least one: when that is not covered either, the check at the allocation refuses the graph again. `depth`: no change helps
static inline int llama_lm_pipe_depth_fit(int depth, size_t over, size_t pending, size_t headroom, size_t free_now) {
    if (depth <= 1 || pending == 0) {
        return depth;
    }
    const size_t slot = (pending + depth - 1)/depth; // an arena that exists already makes it too small: fewer slots than needed at worst
    const size_t left = free_now > over + headroom ? free_now - over - headroom : 0;
    return (int) std::clamp<size_t>(left/slot, 1, depth - 1);
}

// whether a refused range gets the second ask at all: the earlier rule asked only up to the merged graph cap
static inline bool llama_lm_topup_allowed(size_t over, size_t grow_max, bool from_growth) {
    return from_growth || over <= grow_max;
}

// the alloc limit for the retry of a range whose growth the loan (or the free memory) covers
static inline size_t llama_lm_topup_limit(size_t over, size_t grow_max, bool from_growth) {
    return from_growth ? std::max(grow_max, over) : grow_max;
}

// the up-front need of a group of k with the learned growth per member in place of the estimate where it is larger
static inline size_t llama_lm_lend_need(size_t need_est, int k, size_t pm_est, size_t pm_learned) {
    if (k < 2 || pm_learned <= pm_est) {
        return need_est;
    }
    return need_est + (size_t) (k - 1)*(pm_learned - pm_est);
}

// growth per member measured on earlier groups, per mode, with the end position of the range it was measured on
struct llama_lm_growth_learned {
    static const int N = 8;
    int64_t pos[2][N] = {};
    size_t  pm [2][N] = {};
    int     n  [2]    = { 0, 0 };

    // keeps the largest growth per position; the slot of the smallest growth goes when full
    void add(bool pf, int64_t pos_end, size_t per_member) {
        const int m = pf ? 1 : 0;
        if (per_member == 0) {
            return;
        }
        for (int i = 0; i < n[m]; ++i) {
            if (pos[m][i] == pos_end) {
                pm[m][i] = std::max(pm[m][i], per_member);
                return;
            }
        }
        if (n[m] < N) {
            pos[m][n[m]] = pos_end;
            pm [m][n[m]] = per_member;
            n[m]++;
            return;
        }
        int lo = 0;
        for (int i = 1; i < N; ++i) {
            if (pm[m][i] < pm[m][lo]) {
                lo = i;
            }
        }
        if (per_member > pm[m][lo]) {
            pos[m][lo] = pos_end;
            pm [m][lo] = per_member;
        }
    }

    // the largest growth measured at or before pos_end (the growth rises with the position), 0 if none
    size_t at(bool pf, int64_t pos_end) const {
        const int m = pf ? 1 : 0;
        size_t r = 0;
        for (int i = 0; i < n[m]; ++i) {
            if (pos[m][i] <= pos_end) {
                r = std::max(r, pm[m][i]);
            }
        }
        return r;
    }
};

// growth per member of refused graphs, each from the position its group ended at on (the masks grow with the position). One value from the
// lowest position on was wrong after a long chat: NemoChonk on an RTX 5080, a small refusal near 7K tokens and a large one near 200K gave
// groups of 1 for every later prompt, a 16K prompt read 771 instead of 1130 tok/s (LLAMA_MOE_LAYER_MAJOR_LEARN_STEPS=0 restores it)
struct llama_lm_refused_steps {
    static const int N = 8;
    int64_t pos[N] = {}; // both rise
    size_t  pm [N] = {};
    int     n      = 0;

    size_t at(int64_t pos_end) const {
        size_t r = 0;
        for (int i = 0; i < n && pos[i] <= pos_end; ++i) {
            r = pm[i];
        }
        return r;
    }

    void add(int64_t pos_end, size_t per_member) {
        if (per_member <= at(pos_end)) {
            return;
        }
        int64_t p[N + 1];
        size_t  g[N + 1];
        int     m = 0;
        bool    in = false;
        for (int i = 0; i <= n; ++i) {
            if (!in && (i == n || pos[i] >= pos_end)) {
                p[m] = pos_end;
                g[m++] = per_member;
                in = true;
            }
            if (i < n && (pos[i] < pos_end || pm[i] > per_member)) {
                p[m] = pos[i];
                g[m++] = pm[i];
            }
        }
        if (m > N) {
            // full: the two closest steps become one, the larger growth from the lower position on
            int c = 0;
            for (int i = 1; i + 1 < m; ++i) {
                if (g[i + 1] - g[i] < g[c + 1] - g[c]) {
                    c = i;
                }
            }
            g[c] = g[c + 1];
            for (int i = c + 1; i + 1 < m; ++i) {
                p[i] = p[i + 1];
                g[i] = g[i + 1];
            }
            m--;
        }
        for (n = 0; n < m; ++n) {
            pos[n] = p[n];
            pm [n] = g[n];
        }
    }
};

// what the groups of one kind of prompt learned: a prompt decoded in a window (llama_set_prompt_window) and a one-pass prompt keep their
// own. On a 12 GB plan of Qwen4 the refused graph of 2 ubatches of a 2K prompt gave 777 MiB per member; the 6 members of an 8K prompt
// need 894 MiB together, and the ask with the shared value was 4224 MiB: groups of 3 and no staging slots (1213 instead of 2018 tok/s)
struct llama_lm_learned {
    size_t  pm          = 0;        // growth per member of a refused graph and the position it was measured at
    int64_t pos         = -1;
    size_t  refused_min = SIZE_MAX; // smallest refused group and the position up to which it holds
    int64_t refused_pos = 0;
    llama_lm_growth_learned growth;
    llama_lm_refused_steps  steps;
};

// the ubatches of the group of a prompt with in-call checkpoint cuts at `cuts`: it ends before a remainder too short to join. A remainder
// that joins is a member too: not counted, the loan was one member short (12 GB plan: 179 instead of 288 MiB left free)
static inline int llama_lm_cut_members(const std::vector<int64_t> & cuts, int64_t at, int64_t n_all, int64_t n_ubatch, int64_t min_batch, int64_t n_small, int n_join) {
    int k = 0;
    for (size_t i = 0; i <= cuts.size(); ++i) {
        const int64_t end = i < cuts.size() ? cuts[i] : n_all;
        if (end <= at) {
            continue;
        }
        const int64_t rem = (end - at) % n_ubatch;
        k += (int) ((end - at)/n_ubatch) + (rem >= min_batch);
        if (rem > 0 && rem < min_batch) {
            if (rem <= n_small || n_join-- <= 0) {
                break;
            }
            k++;
        }
        at = end;
    }
    return k;
}
