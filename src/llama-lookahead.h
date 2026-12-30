// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

struct llama_model;
struct llama_ubatch;

// one background thread that reads a lazily read table before its rows are needed. Not created if both are off (unset or 0)
//   LLAMA_LAZY_LOOKAHEAD: the rows of the prompt tokens that follow the current ubatch, so that the disk works while the ubatches compute
//   LLAMA_LAZY_READ_ONCE: the whole table once after the load, if the RAM has room for it. Only while the model is idle, in steps of about
//     5 ms, so that it does not hold up the reads of a prompt on any disk
struct llama_row_lookahead {
    // tokens to read ahead, 0 = off
    static size_t n_max();

    // bytes of RAM that must stay available beside the table to read it once, 0 = off
    static size_t read_once_reserve();

    llama_row_lookahead(const ggml_tensor * tensor) : tensor(tensor) {}
    ~llama_row_lookahead();

    // the rows of the tokens at positions [pos, pos + n_tokens) of sequence owner
    void push(llama_seq_id owner, llama_pos pos, size_t n_tokens, std::vector<int32_t> rows);

    // drop what the thread has not started yet, at most one push is still read after this
    void clear(llama_seq_id owner);

    // whether the thread is done with the rows of this token
    // a wrong answer costs time only: a row that was not prefetched is read by the page fault of its first use
    bool covers(llama_seq_id owner, llama_pos pos);

    // start to read the whole table (LLAMA_LAZY_READ_ONCE), call it when the load is over. It ends early when the RAM gets short
    // n_mapped: bytes of other weights that are used from the page cache, the table must not push them out
    void read_once(size_t n_mapped);

    // a batch runs: read_once() pauses
    struct use {
        use(llama_row_lookahead * la) : la(la) { if (la) { la->n_use++; } }
        ~use() { if (la) { la->t_use = ggml_time_us(); la->n_use--; } }
        use(const use &) = delete;
        use & operator=(const use &) = delete;
    private:
        llama_row_lookahead * la;
    };

private:
    void run();
    void read_rows(const std::vector<int32_t> & rows); // in calls of at most about 100 ms, until stop or clear()
    bool read_next(); // false = nothing left to read

    const ggml_tensor * tensor;

    std::mutex              mutex;
    std::condition_variable cv;
    std::thread             thread;
    std::atomic<bool>       stop { false };

    struct part {
        llama_seq_id         owner;
        llama_pos            pos;
        llama_pos            pos_end;
        std::vector<int32_t> rows;
    };
    std::deque<part> queue;
    std::atomic<llama_seq_id> owner_cur { -1 }; // of the part being read, -1 if none or cleared

    std::map<llama_seq_id, std::vector<std::pair<llama_pos, llama_pos>>> done;

    std::atomic<int>     n_use { 0 };
    std::atomic<int64_t> t_use { 0 }; // us, end of the last use

    size_t  n_rows_call = 64;  // rows per call, follows the speed of the disk

    bool    once       = false;
    size_t  once_pos   = 0; // bytes of the table read by read_once()
    size_t  once_check = 0; // the next look at the available RAM
    size_t  once_need  = 0; // how much of it must be available
    size_t  once_chunk = 512u << 10; // follows the speed of the disk
    int64_t t_once     = 0; // us

    size_t n_pushed  = 0; // rows
    size_t n_dropped = 0;
    size_t n_covered = 0; // prompt tokens whose rows were there in time
    size_t n_missed  = 0;
};

// LLAMA_ROWS_AHEAD=1 (off by default): the rows of the host tables that the next ubatch of a prompt reads (the token embeddings and the
// per-layer embeddings) are gathered by a thread while the device computes the current ubatch. They are graph inputs in pinned memory then,
// not a CPU split in front of the first device split.
// Same bytes as GET_ROWS: the ids are compared before the graph runs, a ubatch that was not foreseen gathers its rows then
struct llama_rows_ahead {
    static bool enabled();

    // nullptr if the model has no such table. backend: the one device backend that reads the rows, it must have events
    static std::unique_ptr<llama_rows_ahead> create(const llama_model & model, ggml_backend_t backend, uint32_t n_ubatch);
    ~llama_rows_ahead();

    enum part { TOK, PLE, N_PARTS };

    struct slot {
        ggml_backend_buffer_ptr buf;
        ggml_backend_event_ptr  ev;           // the end of the last graph that read the slot
        bool                    ev_on = false;
        bool                    busy  = false; // the thread has work for it
        llama_pos               pos   = -1;    // the ubatch the rows were gathered for, -1 = none or used
        llama_pos               pos_used = -1; // the ubatch of the current graph that reads them: its first position ...
        llama_seq_id            seq_used = -1; // ... and its sequence, two prompts of a group can begin at the same position
        size_t                  n     = 0;     // tokens
        std::vector<int32_t>     ids[N_PARTS]; // what the slot holds
        std::vector<llama_token> tokens;       // the work of the thread, with n_prev tokens before them
    };

    // the tokens of the batch that is decoded next, n = 0 if its rows cannot be foreseen
    void batch(const llama_token * tokens, const llama_pos * pos, size_t n);

    // more tokens of the same sequence behind the batch, from position pos on
    void batch_add(const llama_token * tokens, llama_pos pos, size_t n);

    // a new graph is made
    void begin() { used.clear(); }

    // the slot for the rows of a ubatch of the graph, the same one for all parts, nullptr = use GET_ROWS
    slot * acquire(const llama_ubatch & ubatch);

    // the F32 input [width, n_rows] in the slot, nullptr if the slot does not hold rows of tab
    ggml_tensor * input(ggml_context * ctx, const slot * s, part p, const ggml_tensor * tab, int64_t n_embd, int64_t n_tokens) const;

    // before the graph runs: the slot holds exactly the rows ids
    void finish(slot * s, part p, const std::vector<int32_t> & ids);

    // gather the rows of the n ubatches behind this one, does not wait. n > 1: a prompt that is read in layer-major groups
    void next(const llama_ubatch & ubatch, size_t n_ahead);

    // the graph of the acquired slots was queued
    void queued();

    static constexpr uint32_t n_min  = 64; // tokens, smaller ubatches use GET_ROWS
    static constexpr size_t   n_prev = 8;  // tokens before a row's own that may select it

private:
    llama_rows_ahead(const llama_model & model, ggml_backend_t backend) : model(model), backend(backend) {}

    void run();
    slot * slot_free(size_t n_max); // neither used nor waited for, a new one if there is none and there are fewer than n_max
    void gather(slot & s, part p, int n_threads);
    void wait(slot & s);
    void check(const slot & s, part p, size_t n);

    const llama_model & model;
    ggml_backend_t      backend;
    struct table {
        const ggml_tensor * t       = nullptr;
        int64_t             n_width = 0; // floats per id
        size_t              offs    = 0; // in the slot
    };
    table    tabs[N_PARTS];
    uint32_t n_ubatch = 0;

    std::vector<std::unique_ptr<slot>> slots;
    size_t              slot_size = 0;
    std::vector<slot *> used; // by the graph that is built or runs
    std::deque<slot *>  work;

    std::vector<llama_token> b_tokens;
    std::vector<llama_pos>   b_pos;

    std::mutex              mutex;
    std::condition_variable cv;
    std::thread             thread;
    bool                    stop = false;

    size_t n_hit = 0, n_miss = 0;
};
