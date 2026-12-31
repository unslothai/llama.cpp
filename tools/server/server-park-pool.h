// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// [TAG_PREEMPT] Warm host buffers for swap parks.
//
// A swap park copies a sequence's state into a std::vector<uint8_t> that the slot sizes with resize() from empty, and
// the resume frees it with shrink_to_fit(). A park of a few hundred MiB therefore maps fresh pages every time: the
// zero fill of resize() faults in and clears every 4 KiB page before the copy, and the free unmaps them again. With
// LLAMA_PREEMPT_PARK_KEEP_MIB=N (N > 0) the released buffers stay in this process-wide pool, up to N MiB in total, and
// the next park takes the smallest one that holds its state, already faulted in. On Linux, LLAMA_PREEMPT_PARK_HUGEPAGE=1
// also advises new pool buffers for huge pages (off by default: with the common THP defrag=madvise setting the first
// touch can stall in direct compaction). The bytes a park writes are the same either way: only where they live changes.
// Unset or 0: take() is resize() and give() is clear() + shrink_to_fit(), exactly as before.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

class server_park_pool {
public:
    // read once per process
    static size_t keep_bytes_env() {
        static const size_t res = [] {
            const char * v = std::getenv("LLAMA_PREEMPT_PARK_KEEP_MIB");
            if (v == nullptr || *v == '\0') {
                return (size_t) 0;
            }
            const long long mib = std::atoll(v);
            return mib > 0 ? (size_t) mib * 1024 * 1024 : (size_t) 0;
        }();
        return res;
    }

    static server_park_pool & instance() {
        static server_park_pool pool(keep_bytes_env());
        return pool;
    }

    explicit server_park_pool(size_t keep_bytes) : keep(keep_bytes) {}

    bool enabled() const {
        return keep > 0;
    }

    // v holds exactly n bytes afterwards. Disabled: v.resize(n). Enabled: a buffer that already has the capacity is kept,
    // else the smallest pooled buffer with the capacity is moved in, else a new one is allocated. The contents of a reused
    // buffer are unspecified (the park overwrites all n bytes). May throw std::bad_alloc like resize().
    void take(std::vector<uint8_t> & v, size_t n) {
        if (!enabled()) {
            v.resize(n);
            return;
        }
        if (n == 0) {
            give(v);
            return;
        }
        if (v.capacity() >= n) {
            // growing inside the capacity zero-fills only the tail, shrinking never reallocates
            v.resize(n);
            n_reused++;
            return;
        }
        give(v);
        {
            std::lock_guard<std::mutex> lock(mtx);
            size_t best = bufs.size();
            for (size_t i = 0; i < bufs.size(); ++i) {
                if (bufs[i].capacity() >= n && (best == bufs.size() || bufs[i].capacity() < bufs[best].capacity())) {
                    best = i;
                }
            }
            if (best < bufs.size()) {
                v = std::move(bufs[best]);
                bufs.erase(bufs.begin() + (std::ptrdiff_t) best);
                held -= v.capacity();
                v.resize(n);
                n_reused++;
                return;
            }
        }
        // states grow by a few cells per park: reserve 1/8 more, so the next park of this sequence still fits. The tail
        // is address space only until a park writes it
        const size_t huge = (size_t) 2 << 20;
        const size_t cap  = std::max(n, ((n + n/8 + huge - 1)/huge)*huge);
        std::vector<uint8_t> nv;
        nv.reserve(cap);
        advise_huge(nv.data(), cap);
        nv.resize(n);
        v = std::move(nv);
        n_fresh++;
    }

    // v is empty afterwards. Disabled: clear() + shrink_to_fit(). Enabled: the buffer joins the pool when it fits the
    // limit, the oldest pooled buffers leaving first; a buffer larger than the whole limit is freed.
    void give(std::vector<uint8_t> & v) {
        if (!enabled() || v.capacity() == 0 || v.capacity() > keep) {
            v.clear();
            v.shrink_to_fit();
            return;
        }
        std::vector<uint8_t> tmp = std::move(v);
        v = std::vector<uint8_t>();
        std::lock_guard<std::mutex> lock(mtx);
        while (!bufs.empty() && held + tmp.capacity() > keep) {
            held -= bufs.front().capacity();
            bufs.pop_front();
        }
        held += tmp.capacity();
        bufs.push_back(std::move(tmp));
    }

    // host memory the pool holds beyond the parked states
    size_t held_bytes() const {
        std::lock_guard<std::mutex> lock(mtx);
        return held;
    }

    size_t n_buffers() const {
        std::lock_guard<std::mutex> lock(mtx);
        return bufs.size();
    }

    size_t keep_bytes() const {
        return keep;
    }

    // parks served from a warm buffer / from a new allocation (single server thread: plain counters)
    size_t n_reused = 0;
    size_t n_fresh  = 0;

private:
    static bool huge_env() {
        static const bool res = [] {
            const char * v = std::getenv("LLAMA_PREEMPT_PARK_HUGEPAGE");
            return v != nullptr && std::atoi(v) > 0;
        }();
        return res;
    }

    static void advise_huge(void * p, size_t n) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (!huge_env()) {
            return;
        }
        // only the 2 MiB aligned interior can take huge pages; a failure (THP off) changes nothing
        constexpr uintptr_t huge = (uintptr_t) 2 << 20;
        const uintptr_t b = ((uintptr_t) p + huge - 1) & ~(huge - 1);
        const uintptr_t e = ((uintptr_t) p + n) & ~(huge - 1);
        if (p != nullptr && e > b) {
            (void) madvise((void *) b, (size_t) (e - b), MADV_HUGEPAGE);
        }
#else
        (void) p;
        (void) n;
#endif
    }

    const size_t                      keep;
    mutable std::mutex                mtx;
    std::deque<std::vector<uint8_t>>  bufs;
    size_t                            held = 0;
};
