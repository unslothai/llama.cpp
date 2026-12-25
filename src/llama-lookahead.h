// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "llama.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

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
