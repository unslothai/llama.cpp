// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>
#include <exception>
#include <thread>
#include <vector>

// Threads that help with a piece of work. The system can refuse a new thread (a limit of the user or of the container, no memory): that costs
// time and never the process. Every thread that did start is joined, also when an exception passes by.
class llama_helper_threads {
public:
    llama_helper_threads() = default;
    ~llama_helper_threads() { join(); }

    llama_helper_threads(const llama_helper_threads &) = delete;
    llama_helper_threads & operator=(const llama_helper_threads &) = delete;

    // false: no thread, the caller does this part itself
    template <typename F>
    bool start(const F & fn) {
        try {
            threads.emplace_back(fn);
            return true;
        } catch (const std::exception &) { // std::system_error, std::bad_alloc
            return false;
        }
    }

    void join() {
        for (auto & t : threads) {
            t.join();
        }
        threads.clear();
    }

private:
    std::vector<std::thread> threads;
};

// a thread that stays: false if the system refuses it
template <typename F>
bool llama_thread_start(std::thread & thread, const F & fn) {
    try {
        thread = std::thread(fn);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

// fn(beg, end) over [0, n) in n_parts parts: the caller does the first one, and those that found no thread
template <typename F>
void llama_parallel_parts(int64_t n, int n_parts, const F & fn) {
    const int64_t per  = (n + n_parts - 1)/n_parts;
    const auto    part = [&fn, n, per](int t) { fn(std::min(n, t*per), std::min(n, (t + 1)*per)); };

    llama_helper_threads helpers;
    int t = 1;
    while (t < n_parts && helpers.start([&part, t] { part(t); })) {
        ++t;
    }
    part(0);
    for (; t < n_parts; ++t) {
        part(t);
    }
}
