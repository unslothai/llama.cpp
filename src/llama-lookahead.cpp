// SPDX-License-Identifier: AGPL-3.0-only
#include "llama-lookahead.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-mmap.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

size_t llama_row_lookahead::n_max() {
    static const size_t n = []() -> size_t {
        const char * e = getenv("LLAMA_LAZY_LOOKAHEAD");
        const long   v = e ? atol(e) : 0;
        return v <= 0 ? 0 : v == 1 ? 8192 : (size_t) v; // 8192 tokens of Qwen4 are about 380 MB of pages
    }();
    return n;
}

size_t llama_row_lookahead::read_once_reserve() {
    static const size_t n = []() -> size_t {
        const char * e = getenv("LLAMA_LAZY_READ_ONCE");
        const long   v = e ? atol(e) : 0;
        return v <= 0 ? 0 : (v == 1 ? 4096 : (size_t) v)*1024*1024; // 1 or a number of MiB
    }();
    return n;
}

void llama_row_lookahead::read_once(size_t n_mapped) {
    if (read_once_reserve() == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (once) {
            return;
        }
        once     = true;
        once_pos = once_check = 0;
        once_need = ggml_nbytes(tensor) + n_mapped + read_once_reserve();
        t_once   = ggml_time_us();
        if (!thread.joinable()) {
            thread = std::thread([this] { run(); });
        }
    }
    cv.notify_one();
}

// bytes of [addr, addr + size) that are in the page cache, size if the system cannot tell
// (Linux reports all pages of a file that the user neither owns nor may write)
static size_t llama_n_bytes_cached(const char * addr, size_t size) {
#ifdef __linux__
    const size_t page  = sysconf(_SC_PAGESIZE);
    const size_t block = 65536*page;
    const char * end   = addr + size;
    const char * beg   = (const char *) ((uintptr_t) addr/page*page);
    std::vector<unsigned char> vec(65536);
    size_t n_missing = 0;
    for (const char * p = beg; p < end; p += block) {
        const size_t n = std::min<size_t>(block, end - p);
        if (mincore(const_cast<char *>(p), n, vec.data()) != 0) {
            return size;
        }
        n_missing += (n + page - 1)/page - std::count_if(vec.begin(), vec.begin() + (n + page - 1)/page, [](unsigned char v) { return v & 1; });
    }
    return size - std::min(size, n_missing*page);
#else
    GGML_UNUSED(addr);
    return size;
#endif
}

bool llama_row_lookahead::read_next() {
    const size_t size = ggml_nbytes(tensor);
    const char * base = (const char *) tensor->data;
    if (once_pos >= once_check) {
        // the page cache counts as available: also the pages of the table that were read, and those of the other mapped weights
        const size_t avail = llama_get_memory_available();
        if (avail < once_need) {
            LLAMA_LOG_INFO("%s: '%s' stays on disk after %zu MiB: %zu MiB of RAM are available, reading all of it needs %zu MiB\n", __func__,
                    tensor->name, once_pos >> 20, avail >> 20, once_need >> 20);
            return false;
        }
        once_check = once_pos + (256u << 20);
    }
    const size_t  n  = std::min(once_chunk, size - once_pos);
    const int64_t t0 = ggml_time_us();
#ifdef _WIN32
    const size_t step = n;
#else
    const size_t step = 128u << 10; // Linux cuts a longer MADV_WILLNEED off at the readahead size of the disk
#endif
    for (size_t i = 0; i < n; i += step) {
        llama_prefetch({ { base + once_pos + i, std::min(step, n - i) } });
    }
    // the call may only start the reads: wait for their end, so that never more than one chunk is in the way of another read
    for (size_t i = 0; i < n; i += step) {
        (void) *(const volatile char *) (base + once_pos + std::min(i + step, n) - 1);
    }
    const int64_t t = ggml_time_us() - t0;
    // about 5 ms per chunk
    if (t > 8000 && once_chunk > (512u << 10)) {
        once_chunk /= 2;
    } else if (t < 3000 && once_chunk < (32u << 20)) {
        once_chunk *= 2;
    }
    once_pos += n;
    if (once_pos < size) {
        return true;
    }
    const size_t n_cached = llama_n_bytes_cached(base, size);
    if (n_cached < size - size/100) {
        LLAMA_LOG_WARN("%s: '%s' was read, but only %zu of %zu MiB are in the RAM\n", __func__, tensor->name, n_cached >> 20, size >> 20);
        return false;
    }
    LLAMA_LOG_INFO("%s: '%s' was read into the RAM, %zu of %zu MiB in %.1f s\n", __func__, tensor->name, n_cached >> 20, size >> 20, (ggml_time_us() - t_once)/1e6);
    return false;
}

void llama_row_lookahead::read_rows(const std::vector<int32_t> & rows) {
    for (size_t i = 0; i < rows.size() && !stop && owner_cur >= 0;) {
        const size_t  n  = std::min(n_rows_call, rows.size() - i);
        const int64_t t0 = ggml_time_us();
        llama_prefetch_rows(tensor, rows.data() + i, n);
        const int64_t t = ggml_time_us() - t0;
        if (t > 100000 && n_rows_call > 16) {
            n_rows_call /= 2;
        } else if (t < 30000 && n_rows_call < 8192) {
            n_rows_call *= 2;
        }
        i += n;
    }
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
        cv.wait(lock, [this] { return stop || once || !queue.empty(); });
        if (stop) {
            return;
        }
        if (queue.empty()) {
            if (n_use > 0 || ggml_time_us() - t_use < 200000) {
                cv.wait_for(lock, std::chrono::milliseconds(20));
                continue;
            }
            lock.unlock();
            const bool more = read_next();
            lock.lock();
            once = more;
            continue;
        }
        const part cur = std::move(queue.front());
        queue.pop_front();
        owner_cur = cur.owner;
        lock.unlock();
        read_rows(cur.rows);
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
