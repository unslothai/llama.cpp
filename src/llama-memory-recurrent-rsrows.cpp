// SPDX-License-Identifier: AGPL-3.0-only
//
// pin-kvu-fast-rsrows: the recurrent state rows of a hybrid memory sized for the resident sequences, not for n_seq_max.
//
// A recurrent memory keeps one state row per sequence (times 1 + n_rs_seq rollback snapshots with MTP, plus the rs_replay
// pending inputs), so `-kvu -np 4` allocates four rows for one user. With a unified cache whose caller keeps at most
// n_seq_resident sequences in it (llama-server --kv-resident-seqs with --preempt-ram parks the others), the memory allocates
// that many rows. The cells vector keeps n_seq_max entries, since cells[seq_id].tail is also the per-sequence metadata;
// only the first `size` cells are data rows. A ubatch whose sequences need more rows than are free finds no slot (llama_decode
// returns 1, as for a full KV cache), and a parked sequence frees its row. The compute reserve uses at most that many
// sequences, since no ubatch can hold more. LLAMA_KVU_RSROWS=0 (or LLAMA_KVU_RESIDENT=0) allocates n_seq_max rows as before.

#include "llama-memory-recurrent.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>

static bool llama_kvu_rsrows_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_KVU_RSROWS");
        return !(s && strcmp(s, "0") == 0);
    }();
    return enabled;
}

uint32_t llama_kvu_rs_rows(uint32_t mem_size, uint32_t n_seq_max) {
    const uint32_t cap = llama_kv_seq_resident_cap();

    if (cap == 0 || cap >= mem_size || mem_size != std::max(1u, n_seq_max) || !llama_kvu_resident_enabled()) {
        return mem_size;
    }

    if (!llama_kvu_rsrows_enabled()) {
        LLAMA_LOG_INFO("%s: LLAMA_KVU_RSROWS=0, recurrent state rows for all %u sequences\n", __func__, n_seq_max);
        return mem_size;
    }

    LLAMA_LOG_INFO("%s: recurrent state rows for %u resident sequences of %u\n", __func__, cap, n_seq_max);

    return cap;
}

bool llama_memory_recurrent::rsrows_limited() const {
    return size < cells.size();
}

uint32_t llama_memory_recurrent::rsrows_free() const {
    uint32_t res = 0;
    for (uint32_t i = 0; i < size; ++i) {
        res += cells[i].is_empty() ? 1 : 0;
    }
    return res;
}

bool llama_memory_recurrent::rsrows_room(const llama_ubatch & ubatch) const {
    if (!rsrows_limited()) {
        return true;
    }

    // as find_slot: a sequence needs a free row unless it owns its tail cell; of the sequences sharing a cell, the last one of
    // the ubatch to move out finds the cell its own
    uint32_t n_need = 0;

    std::map<int32_t, uint32_t> shared;  // tail cell -> sequences of the ubatch on it

    for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id[s*ubatch.n_seq_tokens][0];
        if (seq_id < 0 || (uint32_t) seq_id >= cells.size()) {
            return false;
        }

        const int32_t tail = cells[seq_id].tail;
        if (tail < 0) {
            n_need++;
        } else if (cells[tail].seq_id.size() > 1) {
            shared[tail]++;
        }
    }

    for (const auto & [tail, n] : shared) {
        n_need += n == cells[tail].seq_id.size() ? n - 1 : n;
    }

    const uint32_t n_free = rsrows_free();

    if (n_need > n_free) {
        LLAMA_LOG_DEBUG("%s: the ubatch needs %u state rows, %u of %u are free\n", __func__, n_need, n_free, size);
        return false;
    }

    return true;
}

// the recurrent part of a memory, or nullptr
static const llama_memory_recurrent * llama_kvu_rs_mem(const llama_memory_i * mem) {
    if (const auto * m = dynamic_cast<const llama_memory_recurrent *>(mem)) {
        return m;
    }
    if (const auto * m = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        return m->get_mem_recr();
    }
    if (const auto * m = dynamic_cast<const llama_memory_hybrid_iswa *>(mem)) {
        return m->get_mem_recr();
    }
    return nullptr;
}

uint32_t llama_kvu_rs_reserve_seqs(const llama_memory_i * mem, uint32_t n_seq_max) {
    const auto * rs = llama_kvu_rs_mem(mem);

    if (rs && rs->rsrows_limited() && rs->size > 0) {
        return std::min(n_seq_max, rs->size);
    }

    return n_seq_max;
}

int32_t llama_rs_n_rows(const llama_context * ctx, int32_t * n_free) {
    if (n_free) {
        *n_free = -1;
    }

    const auto * rs = ctx ? llama_kvu_rs_mem(ctx->get_memory()) : nullptr;

    if (!rs || !rs->rsrows_limited()) {
        return -1;
    }

    if (n_free) {
        *n_free = (int32_t) rs->rsrows_free();
    }

    return (int32_t) rs->size;
}
