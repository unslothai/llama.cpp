#pragma once

#include "llama.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// LLAMA_LAZY_LOOKAHEAD: one background thread that prefetches the rows of a lazily read tensor for the prompt tokens that follow the
// current ubatch, so that the disk works while the ubatches compute. Off (unset or 0): never created
struct llama_row_lookahead {
    // tokens to read ahead, 0 = off
    static size_t n_max();

    llama_row_lookahead(const ggml_tensor * tensor) : tensor(tensor) {}
    ~llama_row_lookahead();

    // the rows of the tokens at positions [pos, pos + n_tokens) of sequence owner
    void push(llama_seq_id owner, llama_pos pos, size_t n_tokens, std::vector<int32_t> rows);

    // drop what the thread has not started yet, at most one push is still read after this
    void clear(llama_seq_id owner);

    // whether the thread is done with the rows of this token
    // a wrong answer costs time only: a row that was not prefetched is read by the page fault of its first use
    bool covers(llama_seq_id owner, llama_pos pos);

private:
    void run();

    const ggml_tensor * tensor;

    std::mutex              mutex;
    std::condition_variable cv;
    std::thread             thread;
    bool                    stop = false;

    struct part {
        llama_seq_id         owner;
        llama_pos            pos;
        llama_pos            pos_end;
        std::vector<int32_t> rows;
    };
    std::deque<part> queue;
    llama_seq_id     owner_cur = -1; // of the part being read, -1 if none or cleared

    std::map<llama_seq_id, std::vector<std::pair<llama_pos, llama_pos>>> done;

    size_t n_pushed  = 0; // rows
    size_t n_dropped = 0;
    size_t n_covered = 0; // prompt tokens whose rows were there in time
    size_t n_missed  = 0;
};
