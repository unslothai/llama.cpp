// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, attn_mmap_dir, filter_attn_mmap),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        // glm5-next caches compressor gates beside the keys and they feed a softmax, so quantized -ctk stays F16 here
        const ggml_type type_idx = model.arch == LLM_ARCH_GLM5_NEXT && ggml_is_quantized(type_k) ? GGML_TYPE_F16 : type_k;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells, type = %s\n", __func__, kv_size, ggml_type_name(type_idx));

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_idx, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    // [TAG_RECURRENT_ROLLBACK_MOVES]
    // the second split has one sequence set per ubatch, only for a batch that would lose rollback snapshots
    for (const uint32_t n_seqs_max : { 0u, 1u }) {
        balloc.split_reset(n_seqs_max);

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        if (n_seqs_max == 0 && get_mem_recr()->split_again()) {
            continue;
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    }

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // in place the blocks after a removed cell cannot be pooled again, so only the end of a sequence can go. The server never
    // asks for more on M-RoPE models (no context shift, no cache reuse), other callers get the usual "cannot remove this part"
    if (mem_idx && get_kpool_inplace() && p1 >= 0) {
        for (llama_seq_id s = std::max(seq_id, 0); s < (seq_id < 0 ? (llama_seq_id) mem_idx->get_n_seq_max() : seq_id + 1); ++s) {
            if (p1 <= mem_idx->seq_pos_max(s) && p1 > std::max(p0, mem_idx->seq_pos_min(s))) {
                return false;
            }
        }
    }

    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

void llama_memory_hybrid_idx::lend_swap_state(llama_memory_hybrid_idx & other) {
    lend_swap_recr(other);
    std::swap(kpool_lay,     other.kpool_lay);
    std::swap(kpool_scr,     other.kpool_scr);
    std::swap(mem_idx_stale, other.mem_idx_stale);
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // leading cells with cells[i].second == i
        size_t n_inorder = 0;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // What the graph inputs need of each pool, in step with pools. Unused with LLAMA_QSA_POOL_LISTS_KEEP=0.
        std::vector<int32_t>   pool_rep;     // stream local cell of the last member, its row holds the pooled key
        std::vector<int32_t>   pool_members; // stream local cells of the members, kpool per pool
        std::vector<llama_pos> pool_end;     // position of the last member
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    // Per global cell, how many pools have it as their last member: sequences that share cells share pools too.
    std::vector<uint16_t> n_rep;
    uint32_t              n_rep_kv_size = 0; // cells per stream that n_rep was built for

    // size the counts for the cache, again after a KV lend took over the layout of a smaller one
    void rep_resize(uint32_t kv_size, uint32_t n_stream) {
        if (n_rep_kv_size == kv_size && n_rep.size() == (size_t) kv_size*n_stream) {
            return;
        }
        n_rep_kv_size = kv_size;
        n_rep.assign((size_t) kv_size*n_stream, 0);
        for (const auto & sq : seqs) {
            for (const int32_t c : sq.pool_rep) {
                ++n_rep[(size_t) sq.strm*kv_size + c];
            }
        }
    }

    void pool_push(seq & sq, size_t j, uint32_t kpool, bool lists) {
        sq.pools.push_back((uint32_t) j);
        if (!lists) {
            return;
        }
        for (uint32_t k = 0; k < kpool; ++k) {
            sq.pool_members.push_back((int32_t) sq.cells[j + k].second);
        }
        sq.pool_rep.push_back(sq.pool_members.back());
        sq.pool_end.push_back(sq.cells[j + kpool - 1].first);
        ++n_rep[(size_t) sq.strm*n_rep_kv_size + sq.pool_rep.back()];
    }

    // keep the first n pools of a sequence, its cells may be cut already
    void pool_cut(seq & sq, size_t n, uint32_t kpool) {
        sq.pools.resize(n);
        for (size_t i = n; i < sq.pool_rep.size(); ++i) {
            --n_rep[(size_t) sq.strm*n_rep_kv_size + sq.pool_rep[i]];
        }
        if (n < sq.pool_rep.size()) {
            sq.pool_rep.resize(n);
            sq.pool_end.resize(n);
            sq.pool_members.resize(n*kpool);
        }
    }

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    std::vector<std::pair<llama_seq_id, uint32_t>> new_pools; // the marked pools as sequence and index in its pools, sorted
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    // most pools of any one sequence of the ubatch, a bound on the pools any of its tokens sees
    // UINT32_MAX (unknown) for graph reserve, so the worst case is the scored graph
    uint32_t n_pool_seq_max = UINT32_MAX;
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

// Batch contexts reuse the k-pool tags instead of zero-filling kv_size of them per decode (default on).
// LLAMA_QSA_KPOOL_REUSE=0 turns it off and keeps the per-context allocation. Read once per process.
bool kpool_reuse_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_QSA_KPOOL_REUSE");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    return enabled;
}

// The layout keeps the pool lists of the graph inputs and a ubatch adds only its new pools (default on), instead of a
// walk over every pool of the cache per graph. LLAMA_QSA_POOL_LISTS_KEEP=0 turns it off, same inputs. Read once per process.
bool kpool_lists_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_QSA_POOL_LISTS_KEEP");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    return enabled;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() {
    if (kpool_scr.n_take > 0) {
        LLAMA_LOG_INFO("%s: k-pool scratch reused by %llu of %llu batch contexts (LLAMA_QSA_KPOOL_REUSE=0 turns it off)\n", __func__,
                (unsigned long long) kpool_scr.n_reuse, (unsigned long long) kpool_scr.n_take);
    }
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
        if (kpool_lists_enabled()) {
            LLAMA_LOG_INFO("%s: k-pool lists are kept between graphs (LLAMA_QSA_POOL_LISTS_KEEP=0 turns it off)\n", __func__);
        }
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;
    const bool     lists       = kpool_lists_enabled();

    if (lists) {
        lay.rep_resize(mem_idx->get_size(), n_stream_kv);
    }

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            lay.pool_cut(sq, 0, kpool);
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                sq.n_inorder = std::min(sq.n_inorder, sq.cells.size());
                size_t n = sq.pools.size();
                while (n > 0 && sq.pools[n - 1] + kpool > sq.cells.size()) {
                    --n;
                }
                lay.pool_cut(sq, n, kpool);
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.n_inorder = 0;
            lay.pool_cut(sq, 0, kpool);
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        while (sq.n_inorder < sq.cells.size() && sq.cells[sq.n_inorder].second == sq.n_inorder) {
            ++sq.n_inorder;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                lay.pool_push(sq, j, kpool, lists);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    lay.pool_push(sq, j, kpool, lists);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 64);

    return (uint32_t) (n_pool_stream * (kpool_shared ? llama_kvu_qsa_pool_seqs(this, mem_idx->get_n_seq_max()) : mem_idx->get_n_stream()));
}

uint32_t llama_memory_hybrid_idx::kpool_n_free() const {
    uint32_t n_free = 0;
    for (uint32_t s = 0; s < mem_idx->get_n_stream(); ++s) {
        const auto & cells = mem_idx->get_cells((llama_seq_id) s);
        n_free += mem_idx->get_size() - cells.get_used();
    }

    return n_free;
}

void llama_memory_hybrid_idx::kpool_inplace_raw(size_t cell) {
    if (cell < kpool_done.size()) {
        kpool_done[cell] = 0;
    }
}

void llama_memory_hybrid_idx::kpool_inplace_pool(const std::array<size_t, 8> & members, uint32_t kpool) {
    kpool_done.resize((size_t) mem_idx->get_size()*mem_idx->get_n_stream(), 0);
    for (uint32_t k = 0; k < kpool; ++k) {
        if (kpool_done[members[k]] && !kpool_warned) {
            kpool_warned = true;
            LLAMA_LOG_WARN("%s: a complete QSA block was regrouped, its indexer key is approximate "
                    "(LLAMA_QSA_POOL_INPLACE=0 keeps every raw key)\n", __func__);
        }
    }
    kpool_done[members[kpool - 1]] = 1;
}

bool llama_memory_hybrid_idx::kpool_shared_update(const std::vector<llama_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || kpool_shared || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    if (n_pool <= kpool_n_max()) {
        return false;
    }

    const uint32_t n_pool_max = kpool_n_max();

    kpool_shared = true;
    kpool_stale  = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        st.n_pool_real = std::max(st.n_pool_real, mem->kpool_n_max());
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    reserve_stale(mem->kpool_reserve_stale()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() {
    // give the tags back: every one of them is older than the next build's generation
    if (kpool_lent && kpool_st && mem != nullptr) {
        auto & scr = mem->kpool_scratch_get();
        scr.is_new     = std::move(kpool_st->is_new);
        scr.rep_gen    = std::move(kpool_st->rep_gen);
        scr.generation = kpool_st->generation;
    }
}

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
            if (kpool_reuse_enabled()) {
                // the same tags a multi-ubatch batch keeps between its own ubatches, carried over from the last batch
                auto & scr = mem->kpool_scratch_get();
                scr.n_take  += 1;
                scr.n_reuse += scr.rep_gen.empty() ? 0 : 1;
                if (scr.n_reuse == 1 && !scr.rep_gen.empty()) {
                    LLAMA_LOG_INFO("%s: k-pool scratch reuse engaged, %zu tags kept across batches (LLAMA_QSA_KPOOL_REUSE=0 turns it off)\n",
                            __func__, scr.rep_gen.size());
                }
                kpool_st->is_new     = std::move(scr.is_new);
                kpool_st->rep_gen    = std::move(scr.rep_gen);
                kpool_st->generation = scr.generation;
                scr.is_new.clear();
                scr.rep_gen.clear();
                kpool_lent = true;
            }
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const llama_memory_status res = llama_memory_hybrid_context::get_status();

    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (res == LLAMA_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return LLAMA_MEMORY_STATUS_SUCCESS;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    // in place (n_tok == 0) both are the whole row, see llama_memory_hybrid_idx::get_kpool_inplace
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok >= 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok > 0 ? n_tok : n_embd, n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
    k_src         = k;
    n_embd_pooled = n_embd;
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::view_pooled(int64_t n_pool, int64_t kpool) const {
    const int64_t n_tok = k_src->ne[0] - n_embd_pooled;
    return ggml_view_3d(ctx, k_src, n_embd_pooled, 1, n_pool,
            ggml_row_size(k_src->type, n_embd_pooled), kpool*k_src->nb[1],
            (kpool - 1)*k_src->nb[1] + ggml_row_size(k_src->type, n_tok));
}

// The scheduler places the scoring by what the device accepts: a refused view would move it to the CPU in every QSA layer of
// every small ubatch, with a copy of the keys and two more graph splits each. LLAMA_QSA_VIEW_CHECK=0 skips the question.
bool llama_memory_hybrid_idx::kpool_view_supported() const {
    if (kpool_view_ok >= 0) {
        return kpool_view_ok != 0;
    }
    static const bool check = [] {
        const char * env = getenv("LLAMA_QSA_VIEW_CHECK");
        return env == nullptr || atoi(env) != 0;
    }();
    kpool_view_ok = 1;
    if (!check || mem_idx == nullptr || get_kpool() == 0) {
        return true;
    }
    const int64_t kpool  = get_kpool();
    const int64_t n_embd = hparams_idx.indexer_head_size;
    const int64_t n_head = hparams_idx.indexer_n_head;
    int n_ok = 0;
    for (const uint32_t il : mem_idx->get_layer_ids()) {
        ggml_tensor * k = mem_idx->get_k_storage(il);
        if (k == nullptr || k->buffer == nullptr || k->ne[1] < kpool) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(k->buffer));
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 16*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx { ggml_init(params) };
        // the op of build_qsa_mask for one token, over every pool the cache can hold
        const int64_t n_pool = k->ne[1]/kpool;
        ggml_tensor * keys = llama_memory_hybrid_idx_context::kpool_access(ctx.get(), k, n_embd).view_pooled(n_pool, kpool);
        ggml_tensor * q    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, n_head, 1);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_head, 1);
        ggml_tensor * m    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_pool, 1);
        if (!ggml_backend_dev_supports_op(dev, ggml_lightning_indexer(ctx.get(), q, keys, w, m))) {
            LLAMA_LOG_INFO("%s: %s cannot score the pooled %s keys of layer %u in place, they are gathered instead\n", __func__,
                    ggml_backend_dev_name(dev), ggml_type_name(k->type), il);
            kpool_view_ok = 0;
            return false;
        }
        n_ok++;
    }
    if (n_ok > 0) {
        LLAMA_LOG_INFO("%s: small ubatches score the pooled keys of %d layers in place\n", __func__, n_ok);
    }
    return true;
}

bool llama_memory_hybrid_idx_context::kpool_identity() const {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_QSA_VIEW");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || mem == nullptr || mem->get_mem_idx() == nullptr || kpool_st == nullptr) {
        return false;
    }
    if (mem->get_mem_idx()->get_n_stream() != 1) {
        return false;
    }
    if (!mem->kpool_view_supported()) {
        return false;
    }
    const auto & lay = mem->kpool_layout_get();
    const uint32_t kpool = mem->get_kpool();

    const llama_memory_hybrid_idx::kpool_layout::seq * one = nullptr;
    for (const auto & sq : lay.seqs) {
        if (!sq.cells.empty()) {
            if (one != nullptr) {
                return false;
            }
            one = &sq;
        }
    }
    // the padded pool list must stay inside the storage
    if (kpool_st != nullptr && i_kpool == i_cur && (uint64_t) kpool_pad(kpool_cur().n_pool_ub)*kpool > mem->get_mem_idx()->get_size()) {
        return false;
    }
    if (one == nullptr) {
        return true;
    }
    const auto & c = one->cells;
    // checking only the ends misses a sequence that refilled cells freed by another one
    if (one->strm != 0 || one->n_inorder != c.size()) {
        return false;
    }
    if (!one->pools.empty() && one->pools.back() != kpool*(one->pools.size() - 1)) {
        return false;
    }
    return true;
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
//
// In place (get_kpool_inplace) step 3 overwrites the raw key of the last member, so step 2 marks only pools that the ubatch
// completes. That is enough: pools are kpool consecutive cells from the start of the sequence, seq_rm refuses to remove
// anything but the end of a sequence in this mode, and the M-RoPE positions refuse a shift, so no complete pool is regrouped.
// - the end is cut inside a pool: its last member goes with it, the raw keys of the members that stay were never overwritten
// - seq_cp and a restored state bring the rows along, pooled keys included
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();
    const bool     inplace = mem->get_kpool_inplace();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    st.new_pools.clear();
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            st.new_pools.emplace_back(s, (uint32_t) k);
            ++st.n_new;
            if (inplace) {
                std::array<size_t, 8> members = {};
                for (uint32_t m = 0; m < kpool; ++m) {
                    members[m] = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + m].second;
                }
                mem->kpool_inplace_pool(members, kpool);
            }
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 && !inplace ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub      = 0;
    st.n_pool_seq_max = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const uint32_t n = (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
        st.n_pool_ub     += n;
        st.n_pool_seq_max = std::max(st.n_pool_seq_max, n);
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; inplace && i < ubatch.n_tokens; ++i) {
        mem->kpool_inplace_raw((size_t) lay.seqs[ubatch.seq_id[i][0]].strm*kv_size + sinfo->idxs[i / n_tps][i % n_tps]);
    }

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    if (!std::is_sorted(st.new_pools.begin(), st.new_pools.end())) {
        std::sort(st.new_pools.begin(), st.new_pools.end());
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = mem->kpool_n_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
    if (inplace) {
        // a padded entry overwrites the row it takes, so there are at most as many as cells without a token
        st.n_new_g = std::min(st.n_new_g, st.n_new + mem->kpool_n_free());
    }
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_seq_max() const {
    return kpool_cur().n_pool_seq_max;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = std::max(st.n_new_g, 1u); // 0 in the in-place mode with no free cell: the graph then pools nothing

    const bool by_order = mem->get_kpool_by_order();
    const bool inplace  = mem->get_kpool_inplace();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    // dense [n_pool, n_tokens] mask, or compact I32 [2, n_tokens] [lo, hi) visible-pool range per token
    const bool mask_range = pool_mask->type == GGML_TYPE_I32;
    GGML_ASSERT((mask_range ? pool_mask->ne[0] == 2 : pool_mask->ne[0] == (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    const bool lists = kpool_lists_enabled();
    std::vector<llama_pos> pool_end; // without the kept lists only
    pool_end.reserve(lists ? 0 : n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(!lists && n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new = 0;
    auto add_new = [&](llama_seq_id s, uint32_t j) {
        const auto & sq = lay.seqs[s];
        GGML_ASSERT(i_new < n_new);
        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
        }
        nrep[i_new] = gcell(sq, sq.cells[j + kpool - 1].second);
        if (npos != nullptr) {
            // a pooled key is rotated to the M-RoPE position of its first member
            const uint32_t c = sq.cells[j].second;
            const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
            npos[0*n_new_g + i_new] = sq.cells[j].first;
            npos[1*n_new_g + i_new] = e.y;
            npos[2*n_new_g + i_new] = e.x;
            npos[3*n_new_g + i_new] = sq.cells[j].first;
        }
        ++i_new;
    };

    uint32_t n_pool_real = 0;
    if (lists) {
        for (const auto & [s, k] : st.new_pools) {
            add_new(s, lay.seqs[s].pools[k]);
        }
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];
            seq_pool_start[s] = n_pool_real;

            const size_t n = sq.pools.size();
            if (!seq_in_ub[s] || n == 0) {
                continue;
            }
            GGML_ASSERT(sq.pool_rep.size() == n && sq.pool_end.size() == n && sq.pool_members.size() == n*kpool);
            GGML_ASSERT(n_pool_real + n < n_pool);

            const int32_t c0 = (int32_t) gcell(sq, 0);
            std::transform(sq.pool_rep.begin(), sq.pool_rep.end(), pcell + n_pool_real, [c0](int32_t c) { return c0 + c; });
            std::copy(sq.pool_members.begin(), sq.pool_members.end(), pidx + (size_t) n_pool_real*kpool);
            n_pool_real += (uint32_t) n;
        }
    }

    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; !lists && s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                add_new(s, j);
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    if (!lists) {
        GGML_ASSERT(ip_all == st.n_pool_real);
        n_pool_real = (uint32_t) pool_end.size();
    }
    GGML_ASSERT(n_pool_real == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        // in place the entry overwrites the whole row, so the cell must hold no token: its raw key can still be needed. The
        // search goes on where the last one ended: from cell 0 it would pass every used cell again on every decode
        const bool pad_any = !inplace || st.n_new_g == 0; // no free cell: the entry is not read, see n_new_g
        auto pad_taken = [&](int64_t c) {
            return (lists ? lay.n_rep[c] != 0 : is_rep[c] != 0) || (inplace && !mem->get_mem_idx()->get_cells((llama_seq_id) (c/kv_size)).is_empty(c%kv_size));
        };

        // LLAMA_QSA_POOL_PAD_RESUME=0 starts at cell 0 every time (same result, slower with a full cache)
        static const bool resume = [] {
            const char * e = std::getenv("LLAMA_QSA_POOL_PAD_RESUME");
            return e == nullptr || std::strcmp(e, "0") != 0;
        }();

        int64_t pad_cell = pad_any || !resume ? 0 : mem->kpool_pad_next % n_cells;
        for (uint32_t i = n_new; i < n_new_g; ++i, pad_cell = (pad_cell + 1) % n_cells) {
            for (int64_t n = 0; n < n_cells && !(inplace && pad_any) && pad_taken(pad_cell); ++n) {
                pad_cell = (pad_cell + 1) % n_cells;
            }
            GGML_ASSERT((inplace && pad_any) || !pad_taken(pad_cell));
            mem->kpool_pad_next = pad_cell;
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask_rows = [&](auto * data, uint32_t i_beg, uint32_t i_end) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        // the tokens of a prompt come in order: the pools a token sees start with those of the token before it
        llama_seq_id s_prev  = -1;
        llama_pos    p_prev  = 0;
        uint32_t     nv_prev = 0;
        for (uint32_t i = i_beg; i < i_end; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t np = (uint32_t) lay.seqs[s].pools.size();
            const llama_pos * pe = lists ? lay.seqs[s].pool_end.data() : pool_end.data() + p0;
            uint32_t nv = 0;
            if (by_order) {
                nv = std::min(np, (uint32_t) ((rank[i] + 1)/kpool));
            } else {
                const uint32_t beg = s == s_prev && p >= p_prev ? nv_prev : 0;
                nv = beg == np || pe[beg] > p ? beg : (uint32_t) (std::upper_bound(pe + beg, pe + np, p) - pe);
            }
            s_prev  = s;
            p_prev  = p;
            nv_prev = nv;
            if (mask_range) {
                int32_t * r = (int32_t *) pool_mask->data + 2*(size_t) i;
                r[0] = (int32_t) p0;
                r[1] = (int32_t) (p0 + nv);
            } else {
                T * row = data + (size_t) i*n_pool;
                std::fill(row,           row + p0,      drop);
                std::fill(row + p0,      row + p0 + nv, keep);
                std::fill(row + p0 + nv, row + n_pool,  drop);
            }

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    // the dense mask of a prompt has n_pool values per token, 16 MiB for 1024 tokens at 32K: the rows are independent
    auto fill_mask = [&](auto * data) {
        static const uint32_t n_cpu = std::max(1u, std::thread::hardware_concurrency());
        const size_t   size = mask_range ? 0 : ggml_nbytes(pool_mask);
        const uint32_t n_th = std::min<uint32_t>(std::min(4u, std::max(1u, n_cpu/2)), 1 + (uint32_t) (size >> 20));
        const uint32_t per  = (n_tokens + n_th - 1)/n_th;
        std::vector<std::thread> workers;
        for (uint32_t t = 1; t < n_th; ++t) {
            workers.emplace_back([&, t] { fill_mask_rows(data, std::min(n_tokens, t*per), std::min(n_tokens, (t + 1)*per)); });
        }
        fill_mask_rows(data, 0, std::min(n_tokens, per));
        for (auto & w : workers) {
            w.join();
        }
    };
    if (pool_mask->type == GGML_TYPE_F16 || mask_range) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    // the first cell at or after a position, tried first beside the cell found last: the tokens of a prompt come in order
    llama_seq_id s_last = -1;
    size_t       i_last = 0;
    auto find_cell = [&](llama_seq_id s, const auto & cells, llama_pos pt) {
        if (s == s_last) {
            for (size_t j = i_last > kpool ? i_last - kpool : 0; j < std::min(cells.size(), i_last + 2); ++j) {
                if (cells[j].first >= pt) {
                    if (j > 0 && cells[j - 1].first >= pt) {
                        break; // it is further back
                    }
                    i_last = j;
                    return cells.begin() + j;
                }
            }
        }
        const auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pt, 0u));
        s_last = s;
        i_last = it - cells.begin();
        return it;
    };
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                const auto it = find_cell(s, sq.cells, pt);
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
