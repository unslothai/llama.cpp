// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Prompt ring (LLAMA_MOE_PROMPT_RING, see llama_context::prompt_ring): the arithmetic only, no ggml, so it is unit tested on its own
// (tests/test-moe-prompt-ring.cpp).
//
// During a layer-major prompt group the experts that are not in the MoE cache are uploaded one layer ahead, on a second stream, into
// a ring of device memory paid for by a prompt loan of cache slots. When the split of an expert tensor starts, its routed experts are
// copied into the split's copy as before, the cached ones from the cache and the others from the ring instead of from the host. The
// bytes copied into the split's copy are the same, so the results are the same.
//
// Runs: per expert tensor, the maximal runs of consecutive uncached experts, each followed by min(expert size, 512) bytes of the next
// expert when there is one (the padding the usual upload adds for MMQ). Every upload the usual copy plan makes (a chunk of routed
// uncached experts, ending before a cached expert or with the padding) lies inside one run when the cache did not change in between.
//
// FIFO: the ring is a circular byte buffer of entries (one per expert tensor) in issue order. An entry is written once there is
// room; the room of an entry is taken back only after its consumer copied it out (consumed), so the writes of a later entry never
// overlap the reads of an earlier one.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

struct llama_moe_ring_run {
    int64_t e0;   // first expert
    int64_t e1;   // last expert (inclusive)
    size_t  off;  // host byte offset (e0*expert_size)
    size_t  len;  // bytes, padding included
    size_t  roff; // offset in the entry (sum of the previous runs' len)
};

// the padding the usual upload adds after expert `last`
static inline size_t llama_moe_ring_pad(int64_t last, int64_t n_expert, size_t es) {
    return last < n_expert - 1 ? std::min<size_t>(es, 512) : 0;
}

// runs of the uncached experts (cached[e] == false); returns the bytes of all runs
static inline size_t llama_moe_ring_runs(int64_t n_expert, size_t es, const std::vector<bool> & cached, std::vector<llama_moe_ring_run> & out) {
    out.clear();
    size_t total = 0;
    for (int64_t e = 0; e < n_expert; ) {
        if (cached[e]) {
            e++;
            continue;
        }
        int64_t last = e;
        while (last + 1 < n_expert && !cached[last + 1]) {
            last++;
        }
        const size_t len = (size_t) (last + 1 - e)*es + llama_moe_ring_pad(last, n_expert, es);
        out.push_back({ e, last, (size_t) e*es, len, total });
        total += len;
        e = last + 1;
    }
    return total;
}

// runs of the experts to upload ahead: uncached (cached[e] == false) and, with a prediction, predicted (pred[e] != 0; an empty
// pred predicts every expert)
static inline size_t llama_moe_ring_runs_pred(int64_t n_expert, size_t es, const std::vector<bool> & cached, const std::vector<uint8_t> & pred,
        std::vector<bool> & skip, std::vector<llama_moe_ring_run> & out) {
    skip.assign(n_expert, false);
    for (int64_t e = 0; e < n_expert; ++e) {
        skip[e] = cached[e] || (!pred.empty() && !pred[e]);
    }
    return llama_moe_ring_runs(n_expert, es, skip, out);
}

// the host bytes [off, off + size) as pieces in order: (host offset, size, offset in the entry or SIZE_MAX for bytes no run holds)
struct llama_moe_ring_piece {
    size_t off;
    size_t size;
    size_t roff;
};

static inline void llama_moe_ring_split(const std::vector<llama_moe_ring_run> & runs, size_t off, size_t size, std::vector<llama_moe_ring_piece> & out) {
    out.clear();
    const size_t end = off + size;
    // the first run that ends after off
    auto it = std::upper_bound(runs.begin(), runs.end(), off, [](size_t o, const llama_moe_ring_run & r) { return o < r.off + r.len; });
    size_t pos = off;
    for (; pos < end && it != runs.end() && it->off < end; ++it) {
        if (it->off > pos) {
            out.push_back({ pos, it->off - pos, SIZE_MAX });
            pos = it->off;
        }
        const size_t e = std::min(end, it->off + it->len);
        out.push_back({ pos, e - pos, it->roff + (pos - it->off) });
        pos = e;
    }
    if (pos < end) {
        out.push_back({ pos, end - pos, SIZE_MAX });
    }
}

// offset in the entry of the host bytes [off, off + size), or SIZE_MAX if no run holds all of them
static inline size_t llama_moe_ring_find(const std::vector<llama_moe_ring_run> & runs, size_t off, size_t size) {
    // the last run that starts at or before off
    auto it = std::upper_bound(runs.begin(), runs.end(), off, [](size_t o, const llama_moe_ring_run & r) { return o < r.off; });
    if (it == runs.begin()) {
        return SIZE_MAX;
    }
    --it;
    if (off + size > it->off + it->len) {
        return SIZE_MAX;
    }
    return it->roff + (off - it->off);
}

struct llama_moe_ring_fifo {
    struct item {
        int    id;
        size_t start;
        size_t len;
        bool   consumed;
    };

    size_t cap  = 0;
    size_t head = 0; // next write position
    std::deque<item> q;

    void reset(size_t c) {
        cap  = c;
        head = 0;
        q.clear();
    }

    item * find(int id) {
        for (auto & it : q) {
            if (it.id == id) {
                return &it;
            }
        }
        return nullptr;
    }

    // a contiguous range of len bytes that no live entry uses, or SIZE_MAX
    size_t room(size_t len) const {
        if (len == 0 || len > cap) {
            return SIZE_MAX;
        }
        if (q.empty()) {
            return 0;
        }
        const size_t tail = q.front().start;
        if (head > tail) {
            if (head + len <= cap) {
                return head;
            }
            return len <= tail ? 0 : SIZE_MAX;
        }
        if (head < tail) {
            return head + len <= tail ? head : SIZE_MAX;
        }
        return SIZE_MAX; // head == tail with live entries: full
    }

    // places an entry of len bytes, taking back the room of consumed entries at the front as needed (their ids go to `popped`:
    // the caller orders the new writes after their reads); SIZE_MAX if the front entry is not consumed yet or len > cap
    size_t place(int id, size_t len, std::vector<int> & popped) {
        if (len == 0 || len > cap) {
            return SIZE_MAX;
        }
        for (;;) {
            const size_t s = room(len);
            if (s != SIZE_MAX) {
                q.push_back({ id, s, len, false });
                head = s + len;
                return s;
            }
            if (q.empty() || !q.front().consumed) {
                return SIZE_MAX;
            }
            popped.push_back(q.front().id);
            q.pop_front();
            if (q.empty()) {
                head = 0;
            }
        }
    }
};
