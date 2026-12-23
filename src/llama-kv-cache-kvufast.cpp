// SPDX-License-Identifier: AGPL-3.0-only
//
// pin-kvu-fast-rows: one active sequence of a unified KV cache takes the path of a 1-slot cache.
//
// A unified cache with several slots (-kvu -np N) attends over per-sequence row lists (ggml_flash_attn_ext_rows), so a
// sequence skips the cells of the others. With one active sequence that list is every used cell, the same cells a 1-slot
// cache attends densely, but the row-list kernels give up the dense fast paths. The choice is made per batch from the
// sequences of the batch and the cells they own, never from n_seq_max, -np or kv_unified:
//   - shared: a batch holds the sequence with another one, or the cache holds a cell without it. Sticky: a park (the cells
//     removed, the state restored later) keeps it, so a parked run and a never-parked run take the same path; it clears
//     only when the sequence starts again from position 0 with no cells.
//   - lone: the ubatch has one sequence, it is not shared and every used cell holds it. Its non-SWA caches attend densely,
//     exactly as a 1-slot cache of the same size does (same n_kv, same mask).
// Users that arrive together (one batch) are shared from their first token, so several users keep today's path.
// LLAMA_KVU_FAST_ROWS=0 turns it off (row lists for every ubatch of a unified cache, as before).

#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <cstdlib>
#include <map>

static bool llama_kvufast_rows_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_KVU_FAST_ROWS");
        const bool on = s == nullptr || atoi(s) != 0;
        if (!on) {
            LLAMA_LOG_INFO("%s: LLAMA_KVU_FAST_ROWS=0, a lone sequence of a unified cache keeps the row lists\n", __func__);
        }
        return on;
    }();
    return enabled;
}

void llama_kv_cache::kvufast_batch(const std::vector<llama_ubatch> & ubatches) {
    if (n_stream != 1 || v_cells.empty()) {
        return;
    }

    const auto & cells = v_cells[0];

    // the sequences of the batch and the lowest position each starts at
    std::map<llama_seq_id, llama_pos> seqs;
    for (const auto & ub : ubatches) {
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            for (int32_t j = 0; j < ub.n_seq_id[i]; ++j) {
                const llama_seq_id s = ub.seq_id[i][j];
                if (s < 0 || s >= LLAMA_MAX_SEQ) {
                    continue;
                }
                const llama_pos p = ub.pos ? ub.pos[i] : 0;
                auto it = seqs.find(s);
                if (it == seqs.end()) {
                    seqs.emplace(s, p);
                } else if (p < it->second) {
                    it->second = p;
                }
            }
        }
    }

    // a sequence that starts again from nothing forgets that it was shared
    for (const auto & [s, p0] : seqs) {
        if (p0 == 0 && cells.seq_pos_max(s) < 0) {
            kvufast_shared.reset(s);
        }
    }

    if (seqs.size() > 1) {
        for (const auto & [s, p0] : seqs) {
            kvufast_shared.set(s);
        }
    } else if (seqs.size() == 1) {
        const llama_seq_id s = seqs.begin()->first;
        if (cells.get_used() != cells.seq_n_cells(s)) {
            kvufast_shared.set(s);
        }
    }
}

bool llama_kv_cache::kvufast_lone(const llama_ubatch & ubatch) const {
    if (n_stream != 1 || v_cells.empty() || ubatch.n_seqs_unq != 1 || ubatch.seq_id_unq == nullptr) {
        return false;
    }

    const llama_seq_id s = ubatch.seq_id_unq[0];
    if (s < 0 || s >= LLAMA_MAX_SEQ || kvufast_shared.test(s)) {
        return false;
    }

    const auto & cells = v_cells[0];

    return cells.get_used() > 0 && cells.get_used() == cells.seq_n_cells(s);
}

// LLAMA_KVU_FAST_TRACE=1 logs every switch between the lone and the shared path (warning level, so that it shows)
bool llama_kvufast_trace() {
    static const bool on = [] {
        const char * s = getenv("LLAMA_KVU_FAST_TRACE");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

bool llama_kv_cache::kvufast_dense(const llama_ubatch & ubatch) const {
    if (!llama_kvufast_rows_enabled() || (n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE)) {
        return false;
    }

    const bool lone = kvufast_lone(ubatch);
    if (lone != kvufast_lone_last) {
        kvufast_lone_last = lone;
        if (llama_kvufast_trace()) LLAMA_LOG_WARN("%s: kvu fast rows: %s (seq %d, %u cells)\n", __func__, lone ? "lone, dense" : "shared, row lists",
                ubatch.n_seqs_unq > 0 ? ubatch.seq_id_unq[0] : -1, v_cells.empty() ? 0u : v_cells[0].get_used());
    }

    return lone;
}
