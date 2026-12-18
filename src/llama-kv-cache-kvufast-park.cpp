// SPDX-License-Identifier: AGPL-3.0-only
//
// pin-kvu-fast-parklayout: a lone sequence that is parked comes back in the cells it left.
//
// A lone sequence of a unified cache attends densely over the cells of a 1-slot cache (pin-kvu-fast-rows, -swaring): the
// numbers depend on where its cells sit (the order the attention reads them, n_kv, and for an SWA ring the masked cells of
// the window it already left). A park writes only the cells the sequence still sees, and the restore packs them from the
// head, so a parked lone sequence continued in another layout than a never-parked one (gemma-4 26B, 6144-token prompt:
// another reply under LLAMA_SERVER_PREEMPT_EVERY). While the sequence is lone, the park also remembers in this process where
// its cells were, the head, and the extent of the cells it held (masked SWA cells included); the restore of that sequence
// puts the cells back there when they are free and are the ones it left (else it searches as before), and while it stays
// lone n_kv keeps that extent, as the masked cells a never-parked sequence still holds would. The masked cells themselves
// are not brought back (their data may have been overwritten meanwhile). Nothing is added to the state data, so saved files
// and other processes are unchanged. LLAMA_KVU_FAST_PARKLAYOUT=0 turns it off.

#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <cstdlib>

static bool llama_kvufast_parklayout_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_KVU_FAST_PARKLAYOUT");
        const bool on = s == nullptr || atoi(s) != 0;
        if (!on) {
            LLAMA_LOG_INFO("%s: LLAMA_KVU_FAST_PARKLAYOUT=0, a parked lone sequence is restored from the head\n", __func__);
        }
        return on;
    }();
    return enabled;
}

bool llama_kvufast_trace();

// the memo only serves a cache whose lone sequence attends densely (pin-kvu-fast-rows for a full cache, pin-kvu-fast-swaring for
// an SWA cache): with those off the row lists read the cells as before, and the restore must be the one of the base tree
static bool llama_kvufast_env_on(const char * name) {
    const char * s = getenv(name);
    return s == nullptr || atoi(s) != 0;
}

void llama_kv_cache::kvufast_memo_save(llama_seq_id seq_id) const {
    if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ) {
        return;
    }

    kvufast_memo.erase(seq_id);

    if (!llama_kvufast_parklayout_enabled() || n_stream != 1 || v_cells.empty() || kvufast_shared.test(seq_id)) {
        return;
    }

    static const bool rows_on   = llama_kvufast_env_on("LLAMA_KVU_FAST_ROWS");
    static const bool swaring_on = llama_kvufast_env_on("LLAMA_KVU_FAST_SWARING");
    const bool is_swa = n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE;
    if (is_swa ? !(swaring_on && kvufast_n_ring > 0) : !rows_on) {
        return;
    }

    const auto & cells = v_cells[0];

    // lone: every used cell holds the sequence, and only it
    const uint32_t n_used = cells.get_used();
    if (n_used == 0 || n_used != cells.seq_n_cells(seq_id)) {
        return;
    }

    kvufast_memo_t memo;
    memo.head   = v_heads[0];
    memo.extent = cells.used_max_p1();

    const llama_pos p_max = cells.seq_pos_max(seq_id);

    // the cells the state writes (the unmasked ones, by cell index)
    for (uint32_t i = 0; i < memo.extent; ++i) {
        if (cells.is_empty(i)) {
            continue;
        }
        if (cells.seq_count(i) != 1) {
            return;
        }
        const llama_pos p = cells.pos_get(i);
        if (!llama_hparams::is_masked_swa(n_swa, swa_type, p, p_max)) {
            memo.idxs.push_back(i);
            memo.pos.push_back(p);
        }
    }

    kvufast_memo[seq_id] = std::move(memo);
}

bool llama_kv_cache::kvufast_memo_layout(uint32_t strm, llama_seq_id seq_id, const llama_ubatch & ubatch, uint32_t cell_count, slot_info & sinfo) const {
    auto it = kvufast_memo.find(seq_id);
    if (it == kvufast_memo.end() || strm != 0 || n_stream != 1 || kvufast_shared.test(seq_id)) {
        return false;
    }

    const auto & memo  = it->second;
    const auto & cells = v_cells[0];

    // the restored cells are the ones the sequence left, in the same order, and nobody holds their cells now
    if (memo.idxs.size() != cell_count || cells.get_used() != 0) {
        return false;
    }
    for (uint32_t i = 0; i < cell_count; ++i) {
        if (ubatch.pos[i] != memo.pos[i] || memo.idxs[i] >= cells.size() || !cells.is_empty(memo.idxs[i])) {
            return false;
        }
    }

    sinfo.s0   = 0;
    sinfo.s1   = 0;
    sinfo.strm = { 0 };
    sinfo.idxs = { memo.idxs };

    return true;
}

void llama_kv_cache::kvufast_memo_finish(uint32_t strm, llama_seq_id seq_id, bool placed) {
    auto it = kvufast_memo.find(seq_id);
    if (it == kvufast_memo.end()) {
        return;
    }

    if (placed && strm == 0) {
        v_heads[0]          = it->second.head;
        kvufast_extent_seq  = seq_id;
        kvufast_extent      = it->second.extent;

        if (llama_kvufast_trace()) {
            LLAMA_LOG_WARN("%s: kvu fast parklayout: seq %d back in its %zu cells, head %u, extent %u\n", __func__, seq_id,
                    it->second.idxs.size(), it->second.head, it->second.extent);
        }
    }

    kvufast_memo.erase(it);
}

uint32_t llama_kv_cache::kvufast_n_kv(uint32_t n_kv) const {
    if (kvufast_extent_seq < 0 || n_stream != 1 || v_cells.empty()) {
        return n_kv;
    }

    const auto & cells = v_cells[0];

    // only while the restored sequence is still lone; afterwards (another sequence, a fresh start) the extent is forgotten
    if (kvufast_shared.test(kvufast_extent_seq) || cells.get_used() == 0 || cells.get_used() != cells.seq_n_cells(kvufast_extent_seq)) {
        kvufast_extent_seq = -1;
        return n_kv;
    }

    const uint32_t n_pad = 256;

    return std::max(n_kv, std::min(cells.size(), std::max(n_pad, GGML_PAD(kvufast_extent, n_pad))));
}
