#include "llama-lookahead.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdlib>

size_t llama_row_lookahead::n_max() {
    static const size_t n = []() -> size_t {
        const char * e = getenv("LLAMA_LAZY_LOOKAHEAD");
        const long   v = e ? atol(e) : 0;
        return v <= 0 ? 0 : v == 1 ? 8192 : (size_t) v; // 8192 tokens of Qwen4 are about 380 MB of pages
    }();
    return n;
}

void llama_row_lookahead::push(llama_seq_id owner, llama_pos pos, size_t n_tokens, std::vector<int32_t> rows) {
    if (rows.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        n_pushed += rows.size();
        queue.push_back({ owner, pos, pos + (llama_pos) n_tokens, std::move(rows) });
        if (!thread.joinable()) {
            LLAMA_LOG_INFO("%s: reading the rows of '%s' up to %zu prompt tokens ahead (LLAMA_LAZY_LOOKAHEAD)\n", __func__, tensor->name, n_max());
            thread = std::thread([this] { run(); });
        }
    }
    cv.notify_one();
}

void llama_row_lookahead::clear(llama_seq_id owner) {
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = queue.begin(); it != queue.end();) {
        if (it->owner != owner) {
            ++it;
            continue;
        }
        n_dropped += it->rows.size();
        it = queue.erase(it);
    }
    if (owner_cur == owner) {
        owner_cur = -1;
    }
    done.erase(owner);
}

bool llama_row_lookahead::covers(llama_seq_id owner, llama_pos pos) {
    std::lock_guard<std::mutex> lock(mutex);
    bool res = false;
    const auto it = done.find(owner);
    if (it != done.end()) {
        for (const auto & range : it->second) {
            res = res || (pos >= range.first && pos < range.second);
        }
    }
    (res ? n_covered : n_missed)++;
    return res;
}

void llama_row_lookahead::run() {
    std::unique_lock<std::mutex> lock(mutex);
    while (true) {
        cv.wait(lock, [this] { return stop || !queue.empty(); });
        if (stop) {
            return;
        }
        const part cur = std::move(queue.front());
        queue.pop_front();
        owner_cur = cur.owner;
        lock.unlock();
        llama_prefetch_rows(tensor, cur.rows.data(), cur.rows.size());
        lock.lock();
        if (owner_cur >= 0) {
            auto & ranges = done[cur.owner];
            if (!ranges.empty() && cur.pos >= ranges.back().first && cur.pos <= ranges.back().second) {
                ranges.back().second = std::max(ranges.back().second, cur.pos_end);
            } else {
                ranges.emplace_back(cur.pos, cur.pos_end);
            }
            owner_cur = -1;
        }
    }
}

llama_row_lookahead::~llama_row_lookahead() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv.notify_one();
    if (thread.joinable()) {
        thread.join();
        LLAMA_LOG_INFO("%s: %zu rows of '%s' read ahead (%zu dropped), %zu prompt tokens found theirs in memory, %zu did not\n", __func__,
                n_pushed, tensor->name, n_dropped, n_covered, n_missed);
    }
}
