// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache-hot.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <cstdint>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// resident KV window (--kv-resident)
//

// a request for the llama_kv_cache instances constructed on this thread while a llama_kv_resident_scope holds it:
// the K/V of the layers that pass `layer` go to a buffer that keeps only the pages of the n_cells most recently
// written cells of every sequence (and the first page of every stream) in device memory, the rest in host memory
struct llama_kv_resident_params {
    uint32_t n_cells = 0; // 0 = off
    std::function<bool(int32_t il)> layer;
};

struct llama_kv_resident_scope {
    explicit llama_kv_resident_scope(const llama_kv_resident_params * params);
    ~llama_kv_resident_scope();
};

// [TAG_KVU_RESIDENT] while one is alive, a unified iSWA cache created on this thread sizes its SWA cells for the windows of n
// sequences instead of n_seq_max (0 = off). More sequences may hold cells while their windows fit; when they do not, a ubatch
// finds no slot and the caller parks one (llama-server --preempt-ram). llama_context sets it from cparams.n_seq_resident.
struct llama_kv_seq_resident_scope {
    explicit llama_kv_seq_resident_scope(uint32_t n);
    ~llama_kv_seq_resident_scope();
};

uint32_t llama_kv_seq_resident_cap();

// LLAMA_KVU_RESIDENT=0: n_seq_resident is ignored (the kill switch of the resident cap)
bool llama_kvu_resident_enabled();

//
// llama_kv_cache
//

// while one is alive, the caches created on this thread are written with global row ids, one SET_ROWS across all streams of
// a layer (DSV4): their ctor keeps a layer whose merged write the device cannot run in system memory.
// kv_unified_requested: --kv-unified was given but these caches keep a stream per sequence (for the messages)
// per_stream_ok: the writer switches to per-stream ids when the cache turns per-stream writes on, so only a layer whose single
// stream the device cannot write either is kept in system memory
struct llama_kv_cache_global_rows_scope {
    llama_kv_cache_global_rows_scope(bool kv_unified_requested, bool per_stream_ok = false);
    ~llama_kv_cache_global_rows_scope();
};

// whether a cache layer of n_stream x [n_embd, kv_size] on dev will be written per stream: above UINT32_MAX bytes, where dev
// cannot write all streams at once but can write one, or as LLAMA_KV_SET_ROWS_PER_STREAM says (for writers that must size
// their cache for it before creating it)
bool llama_kv_cache_writes_per_stream(ggml_backend_dev_t dev, ggml_type type, int64_t n_embd, int64_t kv_size, uint32_t n_stream);

// cells a failed state read of this thread wanted (a sequence longer than the cache, or no free slot), 0 if none
// the context uses it to grow a lent KV (LLAMA_KV_LEND) and read the state again
extern thread_local uint32_t llama_kv_cache_restore_need;

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
        // keep the K/V of the filtered layers (all if filter_mmap is null) in a file in this dir, mapped to host memory
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~llama_kv_cache() = default;

    // the K/V of layer il are in the file-backed host buffer
    bool layer_in_file(int32_t il) const { return kv_file_layers.count(il) > 0; }

    // t (or the tensor it views) is in a --kv-offload-dir file, also in a no-alloc load
    static bool tensor_in_file(const ggml_tensor * t);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    // [TAG_PREEMPT] one stream: every sequence draws on the same cells
    bool shares_cells() const override { return get_n_stream() == 1; }

    // [TAG_PREEMPT] counted from the cells of every stream
    int32_t n_cells_used(const llama_seq_id * seq_free, size_t n_seq_free, int32_t * n_reclaimable) const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_wipe(llama_seq_id seq_id)                                                          override;
    bool can_keep_batch() const                                                                 override;
    bool seq_keep_batch(llama_seq_id seq_id, const int32_t * idxs, int32_t n_idxs)               override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;
    llama_pos seq_window_start(llama_seq_id seq_id, llama_pos p_end) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    // [TAG_DRAFT_WINDOW] a full cache gives up old cells of its longest sequences instead of refusing a batch, but not the first n_first
    // tokens of a chat, which the attention keeps looking at. Sequences without a token in the last batches give up theirs first. Only for
    // a draft context: the target checks every draft, so a lost cell costs accepted drafts at most. Nothing is masked, a cell stays
    // visible until it is overwritten
    void set_draft_window(uint32_t n_first) { draft_window = true; draft_first = n_first; }

    uint32_t get_size()     const;

    // KV lend (LLAMA_KV_LEND): a larger copy of src (same layers, types and streams) takes its cells and K/V at the same
    // cell indices, so the cell layout (and with it the attention over the cells) is the one an unlent cache would have;
    // false if the caches differ in a way the copy does not handle
    bool lend_copy_from(const llama_kv_cache & src);

    // KV lend: whether lend_copy_from(src) would copy (it changes nothing when it would not), so a memory that grows
    // two caches together (llama_memory_hybrid_idx: attention KV and indexer) can copy both or neither
    bool lend_can_copy_from(const llama_kv_cache & src) const;

    // KV lend: the first cell index from which the slot search finds every cell free without wrapping around, the
    // largest over the streams of max(head, last used cell + 1)
    uint32_t lend_extent() const;
    // no device memory for more cells: sequences may share blocks of a cache with a window; false if there is nothing to change
    bool lend_share_blocks();

    // KV lend: a copy of the cells and setting them back; a cache made to share these cells (a Gemma4 assistant's view)
    // resets them in its constructor, which is harmless only while they are empty
    llama_kv_cells_vec lend_cells() const { return v_cells; }
    void lend_set_cells(const llama_kv_cells_vec & cells) { v_cells = cells; }

    uint32_t get_n_seq_max() const;

    // A full-size window cache (llama_context_params::swa_full): its owner cuts a sequence back to any position without asking what is
    // left, so a cell outside the window must stay. The cache of the other layers has the same size and never gives a cell away, so it is
    // full first. LLAMA_SWA_FULL_KEEP=0: such cells are overwritten and left out of saved states, as before
    void set_swa_full(bool full);

    uint32_t get_n_stream() const;
    uint32_t get_n_swa()    const { return n_swa; }
    // the masked attention can replace the K/V row lists: no k-pool selection, no sliding window layers
    bool     rows_optional() const { return hparams.indexer_kpool == 0 && hparams.swa_type == LLAMA_SWA_TYPE_NONE; }

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    uint32_t window_seqs(uint32_t n_want) override;
    bool window_stats(llama_memory_window_info & info) const override;
    bool has_window() const { return hot != nullptr; } // --kv-window

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // LLAMA_KV_RANGE=1: the attention reads only the cells from the first to the last one that a token of the ubatch can see, not the cells of
    // other sequences before and after them (an old chat in another slot of a unified cache). Off where a graph names cells by their index.
    // place: also keep the cells of a chat together when it is stored (not in a sliding-window cache, its cells go around)
    void set_kv_range(bool on, bool place) {
        kv_range       = on && n_stream == 1 && !v_trans;
        kv_range_place = kv_range && place && swa_type == LLAMA_SWA_TYPE_NONE;
    }

    // narrow the cells [0, n_kv) of get_n_kv() to [lo, lo + n_kv), lo and n_kv are multiples of the padding of n_kv
    void get_kv_range(const llama_ubatch & ubatch, uint32_t & lo, uint32_t & n_kv) const;

    // active cell count when position p lives in physical cell p; 0 for any non-contiguous layout
    uint32_t get_n_kv_pos_contiguous(const slot_info & sinfo, const llama_ubatch & ubatch) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // LLAMA_FA_UNIFIED_MASK=1: a simple split has a prompt-sized ubatch of several sequences that is one slice,
    // re-split the batch equally so that the per-slice position mask applies (one sequence per slice)
    static bool fa_unified_mask_resplit(const std::vector<llama_ubatch> & ubatches, uint32_t n_seq_max);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    // kv_lo: the first cell of the views, see get_kv_range
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t kv_lo = 0) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t kv_lo = 0) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // for callers that build their own global row ids instead of using set_input_k_idxs / set_input_v_idxs
    // kv_unified_requested: --kv-unified was given but this cache keeps a stream per sequence (for the error hint)
    void disable_set_rows_per_stream(bool kv_unified_requested = false);

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    // [TAG_SWA_KEEP_DRAFT] call after prepare() of the first split: the number of rows for split_reset(.., n_rows_last) if the batch must
    // be split again with the drafts last, so that no ubatch comes after them, else 0
    uint32_t split_again();

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;
    void set_input_k_shift_hot(ggml_tensor * dst, const std::vector<int32_t> * only) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    // kv_lo: the cell of the first column, see get_kv_range
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent, uint32_t kv_lo = 0) const;
    void set_input_cell_pos    (ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t kv_lo = 0) const;

    // idx(i, j) = i*(extent + 1) + rel; out-of-band cells map to the zero column `extent`
    void set_input_pos_rel_flat(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

    // resident KV window: keep the pages of the cells written by the applied ubatch in device memory
    void kv_resident_update(const slot_info & sinfo);

    // KV window (llama-kv-cache-hot.h): give the cells written by the applied ubatch a place in the pool
    void hot_update(const slot_info & sinfo, uint32_t n_kv, const llama_ubatch & ubatch);
    // worst case for the graph reservation
    void hot_reserve();
    // free cells for a saved state that keep its blocks, empty if there are none
    slot_info hot_find_cells(uint32_t strm, const std::vector<uint32_t> & saved) const;
    // the graph of the last ubatch failed: forget the sequences whose older tokens it was moving
    void hot_failed(const llama_kv_hot_plan & plan);
    slot_info hot_find_slot(const llama_ubatch & ubatch) const;
    void hot_get_blocks(const std::vector<llama_seq_id> & seq_ids, std::vector<std::pair<llama_pos, uint32_t>> & res) const;
    bool hot_shift_rest(llama_context * lctx);
    const llama_kv_hot * get_hot() const { return hot.get(); }

private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // one SET_ROWS per stream: Vulkan without 64-bit indexing cannot run a merged write over a layer tensor > 4 GiB
    // env: LLAMA_KV_SET_ROWS_PER_STREAM (0 = never, 1 = any multi-stream cache, unset = layer tensors over 4 GiB)
    bool set_rows_per_stream = false;

    // a layer's device cannot run one SET_ROWS over all its streams but can per stream: write per stream
    bool merged_write_unsupported = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // (batch index, cell) of every entry of the last applied ubatch of up to 64 tokens, see seq_keep_batch() and the tree mask
    std::vector<std::pair<int32_t, uint32_t>> last_cells;

    // [TAG_SWA_PURGE] cells that apply_ubatch() purged outside the slot of a ubatch, recorded while prepare() places ubatches on trial
    struct swa_purge {
        uint32_t              strm;
        std::vector<uint32_t> idxs;
        llama_kv_cells        cells;
    };

    bool                   swa_trial = false;
    std::vector<swa_purge> swa_undo;

    // [TAG_SWA_KEEP_DRAFT] first position in the batch of each sequence whose rows can be taken back, only set during prepare()
    std::unordered_map<llama_seq_id, llama_pos> swa_keep_pos;

    // the cells outside the window are not reused and are part of a saved state, see set_swa_full()
    bool swa_full = false;

    bool     swa_keep_failed = false; // the last prepare() had no room to keep these windows
    uint32_t n_split_again   = 0;     // batches split a second time

    slot_info_vec_t prepare_impl(const std::vector<llama_ubatch> & ubatches);

    // [TAG_DRAFT_WINDOW] see set_draft_window()
    bool     draft_window = false;
    uint32_t draft_first  = 0;
    uint64_t draft_clock  = 0;          // ubatches applied so far
    std::vector<uint64_t> draft_used;   // [seq] draft_clock at its last token

    // the most cells that each sequence of a full cache can keep so that the ubatch fits
    std::vector<uint32_t> draft_window_levels(const llama_kv_cells & cells, const llama_ubatch & ubatch, uint32_t n_tokens) const;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // K/V of the sparse attention layers in a file mapped to host memory (--kv-offload-dir)
    struct kv_file_map {
        void * addr = nullptr;
        size_t size = 0;
        int    fd   = -1;
        ~kv_file_map();
    };
    std::unique_ptr<kv_file_map> kv_file;
    std::set<int32_t>            kv_file_layers;

    // [TAG_KVU_RESIDENT] prepare() also restores the cells apply_ubatch() purges outside the slot: only an SWA cache created under a
    // resident cap (llama_kv_seq_resident_scope), whose SWA cells run out; any other cache keeps the code path as before
    const bool keep_purged_swa = n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE && llama_kv_seq_resident_cap() > 0 && llama_kvu_resident_enabled();

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // resident KV window state, declared after ctxs_bufs so that it goes first on destruction
    struct kv_resident_state {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_backend_buffer_t      buf  = nullptr; // nullptr with no_alloc

        size_t   page       = 0; // bytes
        size_t   dev_bytes  = 0; // device memory of the buffer
        size_t   n_dev      = 0; // device pages
        uint32_t n_cells    = 0; // cells of every stream kept in device memory
        uint32_t sink_cells = 0; // first cells of every stream kept in device memory
        uint64_t tick       = 0;
        uint64_t n_updates  = 0;

        struct region {
            size_t   offs;     // byte offset of the stream in the buffer
            size_t   row;      // bytes per cell
            uint32_t n_recent; // pages for the recent cells
        };
        std::vector<region>   regions;   // one per streamed tensor and stream
        std::vector<uint64_t> page_tick; // last write of each page
        std::vector<uint8_t>  page_hot;

        int  (*set_hot)(ggml_backend_buffer_t, const int32_t *, int) = nullptr;
        void (*stats)(ggml_backend_buffer_t, uint64_t *)             = nullptr;

        ~kv_resident_state();
    } kvres;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    // see set_kv_range
    bool kv_range       = false;
    bool kv_range_place = false;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // KV window, shared with the caches that view the layers of this one; the plan is of this cache only
    std::shared_ptr<llama_kv_hot> hot;
    llama_kv_hot_plan             hot_plan;
    uint32_t                      hot_id  = 0;
    const char *                  hot_why = nullptr; // no window for this cache
    void hot_init(uint32_t kv_size, bool offload, bool no_alloc);

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx, const std::vector<int32_t> * hot_only = nullptr) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;
    void state_write_data_hot(llama_io_write_i & io, const cell_ranges_t & cr) const;
    bool state_read_data_hot (llama_io_read_i  & io, uint32_t strm, const slot_info & sinfo, uint32_t flags, uint32_t n_rot_k_ref, uint32_t n_rot_v_ref);

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
    friend struct llama_kv_row_pack;
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_kv_lo() const { return kv_lo; } // the first of the n_kv cells, see llama_kv_cache::get_kv_range
    uint32_t get_n_kv_pos_contiguous() const;
    uint32_t get_n_kv_rows() const;

    // the row list of a sliding-window cache of one sequence, for a step of n_tokens: 0 = none, because the cells of the window are not
    // fewer than the ones a masked attention reads, or because the step is a prompt
    uint32_t get_n_kv_rows_window(uint32_t n_tokens) const;

    // recent cells are read from another place (--kv-window)
    bool has_window() const { return kv->has_window(); }

    // the input tensor with the lists of rows of this ubatch
    void note_kv_rows(const ggml_tensor * rows) const;
    uint32_t get_size() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    void set_input_cell_pos    (ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    void set_input_pos_rel_flat(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const; // inkling

private:
    llama_memory_status status;

    llama_kv_cache * kv = nullptr;
    llama_context * lctx = nullptr;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    // get_n_kv_pos_contiguous() of ubatch i_cur once applied: the check scans the cells of the sequence, and the
    // graph build or reuse check and set_input each ask for it
    mutable size_t   i_pos_contiguous = SIZE_MAX;
    mutable uint32_t n_pos_contiguous = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_kv_range
    uint32_t kv_lo = 0;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
