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
