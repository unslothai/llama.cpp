// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

// KV lending with LLAMA_KV_LEND_STEP=N: the KV has a multiple of N cells after a growth, with room for N/8 more than the cells
// needed then. Room for N/32 more counts before a prompt is read and when the KV goes back to fewer cells: a prompt that ended just
// below the end of the KV made it grow in the middle of the reply, which stops the writing for 50 to 160 ms. More room than that
// costs more than it saves: with N/8 a prompt of 15,700 tokens grew a KV of 16,384 cells for a reply that then ended in it.
// LLAMA_KV_LEND_REPLY_ROOM=M: room for M cells instead (at most N/8), for launches with longer replies; 0: only the prompt counts
// there, as before.

static inline uint32_t llama_kv_lend_reply_room(uint32_t step, const char * env) {
    return env == nullptr ? step/32 : std::min<uint32_t>(std::max(0, atoi(env)), step/8);
}

// the cells of a KV that holds `need` of them and `room` (at most step/8) for the reply, from n_init up
static inline uint64_t llama_kv_lend_step_for(uint64_t need, uint32_t step, uint32_t room, uint64_t n_init) {
    return need + room <= n_init ? n_init : std::max<uint64_t>(n_init, (need + step/8 + step - 1)/step*step);
}

// true when a prompt that ends at cell `end` has to make a KV of n_phys cells larger before it is read
static inline bool llama_kv_lend_grow_first(uint64_t end, uint32_t room, uint64_t n_phys) {
    return end + room > n_phys;
}

// LLAMA_KV_LEND_COMPUTE_STEPS=N (default 0: off): the device compute buffers that the budget keeps next to a KV of n_cells cells grow with
// it, plus N MiB. Without it the first growth takes the buffers of the full context from the MoE cache: a chat of 45K of 172K tokens
// left 680 MiB of the card unused. They were measured at n_init and at n_logical; at both ends the result is what it was before.
static inline size_t llama_kv_lend_compute_mib(const char * env) {
    return env == nullptr ? 0 : (size_t) std::min(std::max(0, atoi(env)), 65536) << 20;
}

static inline size_t llama_kv_lend_compute_at(size_t c_init, size_t c_max, uint64_t n_init, uint64_t n_logical, uint64_t n_cells, size_t extra) {
    if (n_cells <= n_init) {
        return c_init;
    }
    if (extra == 0 || n_cells >= n_logical || c_max <= c_init) {
        return c_max;
    }
    const double part = (double) (n_cells - n_init)/(double) (n_logical - n_init);
    return std::min(c_max, c_init + (size_t) ((double) (c_max - c_init)*part) + extra);
}

// The full cache just left zero free after a shrink. Only skip a duplicate allocation
// if releasing that same cache still left less than half the 256 MiB margin beside it.
// Use the ordinary first retry, including its rounding. Never change the recovery target.
static inline size_t llama_kv_lend_rebuild_first(size_t want, size_t rejected, size_t free_after) {
    if (rejected == want && want > (64u << 20) && free_after > 0 &&
            (free_after <= want || free_after - want < (128u << 20))) {
        return want/4*3;
    }
    return want;
}
