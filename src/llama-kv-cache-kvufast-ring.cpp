// SPDX-License-Identifier: AGPL-3.0-only
//
// pin-kvu-fast-swaring: a lone sequence of a unified SWA cache keeps the cell layout of a 1-slot cache.
//
// The SWA cache of a unified cache with N slots holds n_swa*N + n_ubatch cells; a 1-slot cache holds n_swa + n_ubatch.
// The slot search wraps at the end of the cache and the masked cells of the window are reused only then, so one sequence
// alone spreads over the whole larger ring and its dense n_kv grows to it (3x at N = 4). While a sequence is lone (see
// llama-kv-cache-kvufast.cpp) and its cells fit the 1-slot ring, its slot search wraps at that ring: the cells, the head
// and n_kv then evolve exactly as in the 1-slot cache, and the ubatch attends densely as there. When nothing fits the ring
// the search covers the whole cache as before. LLAMA_KVU_FAST_SWARING=0 turns it off.

#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <cstdlib>

bool llama_kvufast_trace();

static bool llama_kvufast_swaring_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_KVU_FAST_SWARING");
        const bool on = s == nullptr || atoi(s) != 0;
        if (!on) {
            LLAMA_LOG_INFO("%s: LLAMA_KVU_FAST_SWARING=0, a lone sequence of a unified SWA cache uses the whole ring\n", __func__);
        }
        return on;
    }();
    return enabled;
}

void llama_kv_cache::kvufast_set_ring(uint32_t n_ring) {
    kvufast_n_ring = n_ring;
    if (n_ring > 0 && n_ring < get_size() && llama_kvufast_swaring_enabled()) {
        LLAMA_LOG_INFO("%s: kvu fast swaring: a lone sequence keeps to the first %u of %u SWA cells\n", __func__, n_ring, get_size());
    }
}

uint32_t llama_kv_cache::kvufast_ring(const llama_ubatch & ubatch) const {
    const uint32_t size = get_size();
    if (kvufast_n_ring == 0 || kvufast_n_ring >= size || n_stream != 1 || v_cells.empty() || !llama_kvufast_swaring_enabled()) {
        return size;
    }
    if (ubatch.n_seqs_unq != 1 || ubatch.seq_id_unq == nullptr) {
        return size;
    }

    const llama_seq_id s = ubatch.seq_id_unq[0];
    if (s < 0 || s >= LLAMA_MAX_SEQ || kvufast_shared.test(s)) {
        return size;
    }

    // before the placement: an empty cache, or cells that all hold the sequence and lie in the ring
    const auto & cells = v_cells[0];
    if (cells.get_used() != cells.seq_n_cells(s) || cells.used_max_p1() > kvufast_n_ring) {
        return size;
    }

    if (llama_kvufast_trace()) {
        LLAMA_LOG_WARN("%s: kvu fast swaring: seq %d searches the ring %u (head %u, %u cells, extent %u)\n", __func__, s,
                kvufast_n_ring, v_heads[0], cells.get_used(), cells.used_max_p1());
    }
    return kvufast_n_ring;
}

bool llama_kv_cache::kvufast_ring_dense(const llama_ubatch & ubatch) const {
    if (kvufast_n_ring == 0 || n_swa == 0 || swa_type == LLAMA_SWA_TYPE_NONE || !llama_kvufast_swaring_enabled()) {
        return false;
    }

    const bool dense = kvufast_lone(ubatch) && v_cells[0].used_max_p1() <= kvufast_n_ring;
    if (dense != kvufast_lone_last) {
        kvufast_lone_last = dense;
        if (llama_kvufast_trace()) LLAMA_LOG_WARN("%s: kvu fast swaring: %s (seq %d, %u cells, extent %u of ring %u)\n", __func__,
                dense ? "lone, dense" : "row lists", ubatch.n_seqs_unq > 0 ? ubatch.seq_id_unq[0] : -1,
                v_cells[0].get_used(), v_cells[0].used_max_p1(), kvufast_n_ring);
    }

    return dense;
}
