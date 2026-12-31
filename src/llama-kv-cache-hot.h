// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include "ggml-fa-hot.h"

#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// KV window (--kv-window): the cache stays in its own type (q4_0), except for the blocks of GGML_FA_HOT_BLOCK cells that
// hold recent tokens. Those are read from a pool of blocks of a better type (q8_0 / f16). New tokens are only written to pool
// blocks; a block that leaves the window is converted into the cache.
//
// Which type a block is read in depends on the positions of its tokens and on nothing else: it is hot while one of its tokens is in
// the window of one of its sequences (or a sink). The rows of a block that left the window are kept for n_back more positions, so when
// the end of a sequence moves back (rejected drafts, an edited message) the block is hot again with the same bits.
// Further back only the converted rows are left: seq_window_start() says from where a sequence has to be evaluated again.
//
// The pool holds the windows of n_active sequences. A sequence that needs blocks takes them from the one that was idle longest, whose
// rows go to host memory as they are and come back before its next token. So what a sequence reads never depends on the other ones:
//  - blocks of cells are not shared by sequences with different tokens (llama_kv_cache::hot_find_slot)
//  - each sequence is read through its own list of blocks in the order of its positions (llama_kv_cache::hot_get_blocks)
//  - a ubatch has at most n_active sequences (llama_memory_i::window_seqs); the pool grows if device memory is free
//
// Order within one ubatch: (0) on the host: rows to host memory, then rows from there, (1) blocks that left the window are converted,
// (2) blocks that get new tokens beside old converted ones are brought back, (3) the new tokens are written. A pool block given up in
// (1) can take new tokens in (3).

struct llama_kv_hot_params {
    uint32_t  n_window  = 0; // positions of each sequence that are always read in the better type
    uint32_t  n_sinks   = 0; // first positions of each sequence that are kept in it as well
    uint32_t  n_ubatch  = 0;
    uint32_t  n_seq_max = 1;
    uint32_t  n_active  = 0; // sequences whose windows fit in the pool at the same time, 0 = all
    uint32_t  n_full    = 0; // cells per stream the cache can grow to (KV lending), 0 = its size
    uint32_t  skip      = 0; // see llama_cparams::kv_window_skip
    ggml_type type      = GGML_TYPE_Q8_0;
};

// the caches created on this thread while one is alive get a pool, if they can use one
struct llama_kv_hot_scope {
    explicit llama_kv_hot_scope(const llama_kv_hot_params * params);
    ~llama_kv_hot_scope();
    static const llama_kv_hot_params * request();
    static uint32_t next_id(); // of the caches that ask for a pool, the same for every memory made from the same parameters
private:
    const llama_kv_hot_params * prev;
    const uint32_t              prev_id;
};

// model.create_memory() with the request of cparams: every attention cache it makes takes a pool if it can.
// Not in create_memory() itself, many models override it
llama_memory_i * llama_kv_hot_create_memory(const llama_model & model, const llama_memory_params & params, const llama_cparams & cparams);

// thrown while a graph is built: a node reads or writes the cache without knowing about the pool
struct llama_kv_hot_unsupported : public std::runtime_error {
    llama_kv_hot_unsupported(uint32_t id, const std::string & what) : std::runtime_error(what), id(id) {}
    const uint32_t id; // of the cache
};

// alive while a context applies and computes one ubatch: unless done() is called, every cache that moved blocks for it is told
// that the moves did not happen
// With several ubatches in one scope (a layer-major group) none of them is computed before all are applied: rows that one of them
// writes or reads are not moved on the host.
// owner: the context, sync: waits for all it has submitted
struct llama_kv_hot_ubatch_scope {
    llama_kv_hot_ubatch_scope(const void * owner, std::function<void()> sync);
    ~llama_kv_hot_ubatch_scope();
    static void on_failed(std::function<void()> cb);
    static const llama_kv_hot_ubatch_scope * current();
    static void forget(const void * owner); // the context is gone
    void done() { cbs.clear(); }

    const uint64_t                    id;
    const void * const                owner;
    const std::function<void()>       sync;
private:
    std::vector<std::function<void()>> cbs;
    llama_kv_hot_ubatch_scope * prev;
};

// what the graph of one ubatch does with the blocks, apart from reading them
struct llama_kv_hot_plan {
    struct move {
        int32_t slot;  // pool block
        int32_t block; // stream*n_blocks + block of cells
    };
    std::vector<move>     demote;  // pool -> cache, before the tokens are written
    std::vector<move>     promote; // cache -> pool, after the demotions
    std::vector<move>     pad;     // more moves like demote that change nothing: every prompt graph then has the same shape
    std::vector<uint32_t> cold;    // tokens written to the cache, because no pool block was left for them
    uint32_t n_tokens = 0;
    uint32_t n_kv     = 0;
    uint32_t s0       = 0;
    uint32_t ns       = 1;
};

class llama_kv_hot {
public:
    struct layer {
        int32_t       il;
        ggml_tensor * k;    // the cache tensors [n_embd, kv_size, n_stream]
        ggml_tensor * v;    // nullptr: V is a view of K
        ggml_tensor * pool; // see ggml-fa-hot.h
        ggml_tensor * k_rows; // [n_embd_k, n_rows] of the pool
        ggml_tensor * v_rows;
    };

    llama_kv_hot(const llama_kv_hot_params & params, uint32_t kv_size, uint32_t n_stream, bool no_alloc);
    ~llama_kv_hot();

    static uint32_t blocks_per_seq(const llama_kv_hot_params & params);
    static uint32_t n_slots_for(const llama_kv_hot_params & params, uint32_t kv_size, uint32_t n_stream);
    // a pool beside a cache of that type needs less memory than the whole cache in the better type
    static bool saves(const llama_kv_hot_params & params, uint32_t kv_size, uint32_t n_stream, ggml_type type_k, ggml_type type_v);
    // LLAMA_KV_WINDOW_FORCE=1: a window where it saves no memory or where decoding copies the cache, for tests
    static bool force();

    // nullptr if dev can run the attention over a pool for this layer, else the reason
    // dk, dv: head sizes, V is the first dv elements of the K heads if there is no V tensor
    const char * check_layer(ggml_backend_dev_t dev, const ggml_tensor * k, const ggml_tensor * v,
            int64_t dk, int64_t dv, int64_t n_head, int64_t n_head_kv, uint32_t n_ubatch) const;

    void add_layer(int32_t il, ggml_tensor * k, ggml_tensor * v);
    void alloc();

    void clear();

    // give the blocks the ubatch writes to a pool block; cells already hold the ubatch
    // brings the rows of all its sequences to the pool
    void update(const llama_kv_cells_vec & cells, const std::vector<llama_seq_id> & strm,
            const std::vector<std::vector<uint32_t>> & idxs, llama_kv_hot_plan & plan);
    // largest plan of a ubatch, to reserve its graph
    llama_kv_hot_plan plan_max() const;
    uint32_t n_demote_max() const; // blocks that one ubatch converts at most, with one sequence
    // a context that only reads the cache of another one: the hot blocks of these sequences have to be in the pool
    void ensure(const llama_kv_cells_vec & cells, uint32_t strm, const std::vector<llama_seq_id> & seq_ids);
    // KV lending: everything the pool of another cache of the same layers holds, the new pool gets as many blocks. This cache can have fewer
    // blocks of cells: then nothing of the other ones comes along
    bool can_copy_from(const llama_kv_hot & src) const;
    bool copy_from(const llama_kv_hot & src);
    // room for the windows of n sequences at the same time; false if there is no device memory for it
    bool grow(uint32_t n_active);
    // the graph of plan did not run to its end: takes its moves back, returns the blocks whose rows are lost (stream*n_blocks + block)
    std::vector<int32_t> undo(const llama_kv_hot_plan & plan);
    // if the sequence ended at p_end: the position from which it has to be evaluated again so that its whole window is in the better
    // type, as after a fresh prompt; p_end if nothing is missing
    llama_pos window_start(const llama_kv_cells & cells, uint32_t strm, llama_seq_id seq_id, llama_pos p_end) const;

    // row ids for the tokens of a ubatch: the pool rows of the hot ones, then the cache rows of the cold ones
    void fill_idxs(int64_t * data, const std::vector<llama_seq_id> & strm, const std::vector<std::vector<uint32_t>> & idxs,
            const llama_kv_hot_plan & plan) const;

    // the same moves on the host, for everything that happens outside of the graph of a ubatch
    // a place for the rows of the block in the pool or in host memory, no other block moves for it
    // keep_rows: the block has converted rows that move along
    bool acquire_host(int32_t block, bool keep_rows);
    void copy_stream(uint32_t ssrc, uint32_t sdst);
    // rows of a block that has some (alive), wherever they are. row: within the block
    void rows_get(int32_t block, size_t il, bool is_v, uint32_t row, uint32_t n, void * data) const;
    void rows_set(int32_t block, size_t il, bool is_v, uint32_t row, uint32_t n, const void * data);
    // for rows changed in the pool by a graph of the caller (context shift): the copies in host memory are gone
    void ram_drop_copies();
    void ram_free(int32_t block);
    // blocks with rows in host memory only
    std::vector<int32_t> ram_only() const;
    // exchange: brings blocks to the pool in place of those for which may_leave() is true, returns how many of the first ones came
    size_t bring(const std::vector<int32_t> & blocks, const std::function<bool(int32_t)> & may_leave);
    void   sync() const;
    void   move_to_cache(int32_t block); // converted on the host

    int64_t pool_row(uint32_t strm, uint32_t cell) const {
        const int32_t slot = map[strm*n_blocks + cell/GGML_FA_HOT_BLOCK];
        return slot < 0 ? -1 : int64_t(slot)*GGML_FA_HOT_BLOCK + cell%GGML_FA_HOT_BLOCK;
    }
    int64_t held_row(uint32_t strm, uint32_t cell) const {
        const int32_t slot = held[strm*n_blocks + cell/GGML_FA_HOT_BLOCK];
        return slot < 0 ? -1 : int64_t(slot)*GGML_FA_HOT_BLOCK + cell%GGML_FA_HOT_BLOCK;
    }
    bool alive(int32_t block) const { return held[block] >= 0 || ram[block] >= 0; }

    static void convert(ggml_type src_type, const void * src, ggml_type dst_type, void * dst, int64_t n_rows, int64_t n_embd);

    llama_kv_hot_params params;
    uint32_t n_back; // positions behind the window for which the rows are kept
    uint32_t id = 0;
    const uint32_t kv_size;
    const uint32_t n_stream;
    const uint32_t n_blocks; // per stream
    uint32_t       n_slots;
    uint32_t       generation = 0; // of the pool tensors
    bool           share_blocks = false; // KV lending: the cache could not grow, sequences may share blocks of cells

    std::vector<layer>   layers;
    // all [n_stream][n_blocks]
    std::vector<int32_t> map;       // pool block a hot block is read from, -1 for a cold block or one that is in host memory
    std::vector<uint8_t> is_hot;    // the type the block is read in when its sequences are active
    std::vector<int32_t> held;      // pool block with the rows of the block, also after it left the window
    std::vector<int32_t> ram;       // block of host memory with the same rows, may exist beside the one of the pool
    std::vector<uint8_t> converted; // the cache has the converted rows of the block
    std::vector<int32_t> owner;     // [n_slots] stream*n_blocks + block, -1 for a free one

    uint64_t n_demoted  = 0; // blocks converted
    uint64_t n_back_hits = 0; // blocks hot again from the rows the pool still had
    uint64_t n_promoted = 0; // blocks brought back from converted rows
    uint64_t n_forced   = 0; // blocks converted inside the window, because the pool was full
    uint64_t n_cold     = 0; // tokens that found no pool block at all
    uint64_t n_spilled  = 0; // blocks copied to host memory
    uint64_t n_restored = 0; // blocks copied back
    uint64_t t_moves_us = 0; // time of both
    uint32_t n_ram_max  = 0; // blocks of host memory allocated

    llama_memory_bufs bufs;

private:
    // first position of each sequence that this update evaluates, per stream
    std::vector<llama_pos> window_refs(const llama_kv_cells_vec & cells, const std::vector<llama_seq_id> & strm,
            const std::vector<std::vector<uint32_t>> & idxs) const;
    // how far the newest token of the block is behind its window: > 0 inside, INT32_MAX for a sink, INT32_MIN for an empty block
    int32_t block_need(const llama_kv_cells_vec & cells, const std::vector<llama_pos> & refs, int32_t block) const;
    bool    resize(uint32_t n_new, size_t keep_free, size_t & size);
    struct move { int32_t slot; int32_t ram; };
    struct moves { std::vector<move> out, in; };

    // a pool block that is free or whose rows go to host memory, -1 if all are needed
    // host: it is written before the graph of the ubatch runs, so not one that this graph (or one before it in the scope) still reads
    int32_t take_slot(const llama_kv_cells_vec & cells, const std::vector<llama_pos> & refs, const std::vector<uint8_t> & keep,
            const llama_kv_hot_plan * plan, bool host, moves & mv);
    void    bind(int32_t block, int32_t slot);
    void    unbind(int32_t block); // from the pool
    void    drop(int32_t block);   // all its rows
    int32_t ram_take();
    void    run(const moves & mv); // the copies of a list: first out, then in
    char *  ram_ptr(int32_t r, size_t il, bool is_v) const;
    bool    in_block(const llama_kv_cells_vec & cells, int32_t block, const std::vector<llama_seq_id> & seq_ids) const;
    bool    empty_block(const llama_kv_cells_vec & cells, int32_t block) const;
    uint64_t scope_id() const;

    // host memory in chunks of n_ram_chunk blocks, each laid out as the pool: per layer all K rows, then all V rows
    static constexpr int32_t n_ram_chunk = 16;
    struct chunk { ggml_backend_buffer_ptr buf; std::vector<char> mem; char * base; };
    std::vector<std::shared_ptr<chunk>> ram_chunks;
    std::vector<int32_t> ram_owner;     // per block of host memory, -1 for a free one
    std::vector<size_t>  ram_offs[2];   // per layer, of its K / V rows in a chunk, in rows of one block times n_ram_chunk
    size_t               ram_chunk_size = 0;

    std::vector<uint64_t> seq_used;     // tick of the last ubatch of each sequence
    uint64_t              tick = 0;
    std::vector<uint64_t> slot_scope;   // [n_slots] last scope in which a graph used the pool block
    std::vector<uint64_t> block_scope;  // last scope in which a graph wrote the rows of the block
    std::map<const void *, std::function<void()>> syncs;

    friend struct llama_kv_hot_ubatch_scope;

    uint32_t n_grow_refused = 0;
};

// The pool in the graph under construction. llama_model::build_graph() keeps one alive, so that a cache can add its inputs and
// moves from get_k / cpy_k, whatever memory type or model code the call comes from. finish() gives every FLASH_ATTN_EXT node
// over a cache its pool and throws llama_kv_hot_unsupported for any other use of the cache tensors.
class llama_kv_hot_graph {
public:
    explicit llama_kv_hot_graph(llm_graph_result * res);
    ~llama_kv_hot_graph();

    static llama_kv_hot_graph * current();

    void note_idxs(const ggml_tensor * idxs, const llama_kv_hot * hot);
    void note_rows(const ggml_tensor * rows, const llama_kv_hot * hot); // a list of whole blocks
    void read (const llama_kv_hot & hot, const llama_kv_hot_plan & plan);
    ggml_tensor * write(const llama_kv_hot & hot, const llama_kv_hot_plan & plan, ggml_tensor * cur, ggml_tensor * idxs, int32_t il, bool is_v);
    void finish();

private:
    struct entry {
        const llama_kv_hot      * hot;
        const llama_kv_hot_plan * plan;
        class llm_graph_input_kv_hot * inp;
        std::vector<uint8_t> moved; // per layer
    };

    entry & get(const llama_kv_hot & hot, const llama_kv_hot_plan & plan);
    void    move_layer(entry & e, size_t i);

    llm_graph_result * res;
    llama_kv_hot_graph * prev;
    std::vector<entry> entries;
    std::vector<std::pair<const ggml_tensor *, const llama_kv_hot *>> idxs_of;
    std::vector<std::pair<const ggml_tensor *, const llama_kv_hot *>> rows_of;
    std::vector<const ggml_tensor *> own; // nodes that move or write rows of a pool
};
